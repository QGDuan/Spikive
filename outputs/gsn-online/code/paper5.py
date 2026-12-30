"""FHGS only. Controlled loss and exact pre-reset snapshot comparisons."""
from holdout5 import TMP,OUT,RUN,M,held,sha,config,make_trainer,buffers,donors,write_ply,save
from support5 import conditional
import torch,numpy as np,random,copy,gc,sys,time,json,tempfile,os
from pathlib import Path

def run(sc,arm):
    counter=arm=='counter'
    isolate=arm=='isolate'
    if isolate:arm='dual'
    assert arm in ('dual','rgb','gt','cf','mass','shape','counter')
    c=config(RUN/f'scenes/{sc}/config.json');c['project']=RUN/'corrected'
    sys.path[:0]=[str(c['project']),str(c['project']/'libs')]
    from core.renderer import render
    from utils import ssim
    if arm=='shape':
        import non_diff_mechanism as nd, importlib.util as util
        ref=nd._C
        fn=next((OUT/'variant/non_diff_mechanism').glob('_C*.so'))
        spec=util.spec_from_file_location('shape._C',fn)
        variant=util.module_from_spec(spec);spec.loader.exec_module(variant)
        print('train',variant.__file__,'measure',ref.__file__,flush=True)
        assert variant is not ref and '/variant/' not in ref.__file__ and '/variant/' in variant.__file__
        nd._C=variant
    withheld=[f'{i:04d}' for i in held[sc]]
    base=c['workspace'];tracks=buffers(sc,withheld=withheld);a=donors(base,tracks,workers=2)
    assert not set(a['view'].ravel())&set(withheld)
    with tempfile.TemporaryDirectory(dir=TMP)as temp:
        path=Path(temp);f=path/'prepared';f.mkdir();c['workspace']=f
        for name in ('images','images_undistorted','semantics','images.bin','cameras.bin','points3D.bin'):
            (f/name).symlink_to(base/name)
        ply=f/'points3d_with_features.ply';write_ply(ply,a,False)
        init=sha(ply.read_bytes())
        tr=make_trainer(c,path,3500,prepared=True)
        tr._setup_optimizer()
        gs=tr.gaussians
        assert np.array_equal(gs.get_semantic.detach().cpu().numpy(),a['features'][:,0])
        cams={str(v.image_name):v for v in tr.cameras.ready_cameras('train')}
        assert len(cams)==39 and set(withheld)<=cams.keys()
        keys=sorted(set(cams)-set(withheld));rng=np.random.default_rng(24)
        order=sum([list(rng.permutation(keys))for i in range(107)],[])[:3500]
        assert len(order)==3500 and not set(order)&set(withheld)
        steps=tr.densification
        snapshots=[];audit=[];hist=[];images={}
        def measure(g,it,case,phase='after',record=False):
            lr=next(v['lr']for v in g.optimizer.param_groups if v['name']=='xyz')
            assert not g.get_semantic.requires_grad and g.get_semantic.grad is None
            with torch.no_grad():
                if arm=='shape':
                    z=render(cams[withheld[0]],g,tr.pipe,tr.background)
                    nd._C=ref
                for k in withheld:
                    cam=cams[k];r=render(cam,g,tr.pipe,tr.background);img=r['render'].clamp(0,1);gt=cam.gt_image_cuda().clamp(0,1)
                    if arm=='shape' and k==withheld[0]:
                        assert torch.allclose(z['rend_alpha'],r['rend_alpha'],atol=1.e-6)
                        assert torch.allclose(z['render'],r['render'],atol=1.e-6)
                        change=(z['rend_fgt_dist']-r['rend_fgt_dist']).abs().mean().item()
                        print('identical RGB & alpha, absolute response delta',change);assert change>1e-5
                        del z
                    A=r['rend_alpha'];mass=A.sum().clamp_min(1.e-9)
                    val=dict(scene=sc,arm=case,step=it,phase=phase,view=k,n=g.num_points,lr=lr,psnr=float(-10*torch.log10((img-gt).square().mean())),
                           ssim=float(ssim(img,gt)),coverage=float((A>=.5).float().mean()),mass=float(A.mean()),
                           cost=float(r['rend_fgt_dist'].sum()/mass),conflict=float(r['rend_fcf_dist'].sum()/mass),init=init,order=sha(','.join(order).encode()))
                    snapshots.append(val)
                    if record and k==withheld[2]:images[f'{case}_{it}_{phase}']=A.squeeze().cpu().half().numpy()
                    del r
                if arm=='shape':nd._C=variant
            print('measured',sc,case,it,phase,g.num_points,round(np.mean([z['psnr'] for z in snapshots[-6:]]),3),flush=True)
        def train(g,start,end,case):
            for it in range(start,end+1):
                cam=cams[order[it-1]]
                g.update_learning_rate(it)
                if it%1000==0:g.oneupSHdegree()
                pkg=render(cam,g,tr.pipe,tr.background)
                loss=tr.loss_computer(pkg,cam,it)
                if arm=='mass':
                    F,C=conditional(pkg['rend_alpha'],pkg['rend_fgt_dist'],pkg['rend_fcf_dist'])
                    total=loss['rgb']+.025*(F+C)
                    assert torch.isclose(total.detach(),loss['total'].detach(),atol=1.e-6)
                elif arm in ('dual','shape','counter'):total=loss['total']
                else:total=loss['rgb']+int(arm=='gt')*loss['feature_gt']+int(arm=='cf')*loss['feature_cf']
                total.backward()
                with torch.no_grad():
                    if it%100==0:
                        hist.append(dict(scene=sc,arm=case,step=it,n=g.num_points,camera=str(cam.image_name),loss=float(total.detach()),
                           rgb=float(loss['rgb']),teacher=float(loss['feature_gt']),conflict=float(loss['feature_cf']),
                           lr=next(v['lr']for v in g.optimizer.param_groups if v['name']=='xyz'),median_opacity=float(g.get_opacity.median())))
                    event=it>steps.densify_from_iter and it%steps.densification_interval==0
                    if event:
                        pre=g.num_points
                        old=g.prune_points
                        if it in (3100,3200):measure(g,it,case,'before',True)
                        seen=[]
                        def prune(mask):
                            if seen:
                                # Called after removing split parents, immediately before the cull.
                                if isolate and it in (3100,3200,3500):measure(g,it,case,'pre_cull',True)
                                low=g.get_opacity.flatten()<steps.opacity_cull
                                vs=g.max_radii2D>20 if it>3000 else torch.zeros_like(low)
                                ws=g.get_scaling.max(dim=1).values>.1*tr.cameras_extent if it>3000 else torch.zeros_like(low)
                                big=vs|ws
                                assert torch.equal(mask,low|big)
                                if counter and it==3100:
                                    assert not vs.any() and torch.equal(big,ws)
                                    backup=g._opacity.detach().clone()
                                    common=~low & ~big
                                    n=int((big & ~low).sum())
                                    candidates=torch.where(common)[0].cpu().numpy()
                                    assert len(candidates)>=n
                                    removed=low.clone()
                                    removed[np.random.default_rng(24).choice(candidates,n,replace=False)]=True
                                    trials={'none':low&False,'low':low,'large':big,'both':mask,'random':removed}
                                    try:
                                        for intervention,erase in trials.items():
                                            g._opacity.copy_(backup)
                                            g._opacity[erase]=-100.
                                            measure(g,it,intervention,'hide',True)
                                            for z in snapshots[-6:]:z['n']-=int(erase.sum())
                                    finally:g._opacity.copy_(backup)
                                    assert torch.equal(g._opacity,backup)
                                act=low if case=='size_off' else big if it==3100 and case=='grace' else mask
                                audit.append(dict(scene=sc,arm=case,step=it,prev=pre,split_parents=seen[0],before=g.num_points,
                                  opacity_only=int((low&~big).sum()),size_only=int((big&~low).sum()),both=int((big&low).sum()),
                                  screenspace=int(vs.sum()),removed=int(act.sum()),after=g.num_points-int(act.sum())))
                                mask=act
                            seen.append(int(mask.sum()))
                            old(mask)
                            if counter and it==3100 and len(seen)==2:measure(g,it,'physical','delete',True)
                        g.prune_points=prune
                    if it==3000 and not counter:g.reset_opacity=lambda:None
                    steps.step(it,g,pkg,tr.cameras_extent)
                    if it==3000 and not counter:del g.reset_opacity
                    if event:
                        del g.prune_points
                        assert len(seen)==2 and g.num_points==audit[-1]['after']
                    if it<3500:
                        g.optimizer.step();g.optimizer.zero_grad(set_to_none=True)
                    del pkg,loss,total
                    if arm=='mass':del F,C
                    if it in (1000,2000,3000,3010,3050,3100,3200,3500):measure(g,it,case,'prefix' if it==3000 and not counter else 'after',it>=3000)
        def frozen(g):
            raw=g.get_semantic.detach().cpu().numpy().view('V128').ravel()
            ref=a['features'][:,0].copy().view('V128').ravel()
            assert np.isin(raw,ref).all() and not g.get_semantic.requires_grad and g.get_semantic.grad is None
        try:
            train(gs,1,3100 if counter else 3000 if arm=='dual' else 2000,arm)
            frozen(gs)
            if arm=='dual':
                state=torch.cuda.get_rng_state();state0=torch.get_rng_state()
                for case in (('hard','size_off') if isolate else ('hard','grace','cap')):
                    torch.cuda.set_rng_state(state);torch.set_rng_state(state0)
                    g=copy.deepcopy(gs)
                    assert torch.equal(g.get_opacity,gs.get_opacity)
                    assert next(z['params'][0]for z in g.optimizer.param_groups if z['name']=='xyz')is g._xyz
                    with torch.no_grad():
                        if case=='cap':
                            p=g.get_opacity.clamp_max(steps.opacity_cull)
                            g._opacity=g.replace_tensor_to_optimizer(g.inverse_opacity_activation(p),'opacity')['opacity']
                        else:g.reset_opacity()
                    measure(g,3000,case,'reset',True)
                    train(g,3001,3500,case);frozen(g)
                    del g;gc.collect()
                if isolate:arm='isolate'
                np.savez_compressed(M/(('isolate5'if isolate else 'recover5')+f'_maps_{sc}.npz'),**images)
            if counter:np.savez_compressed(M/f'counter5_maps_{sc}.npz',**images)
            save(M/f'paper5_{arm}_{sc}.csv',snapshots);save(M/f'prune5_{arm}_{sc}.csv',audit);save(M/f'curve5_{arm}_{sc}.csv',hist)
            print('ok',sc,arm,flush=True)
        finally:tr.cleanup()
if __name__=='__main__':run(*sys.argv[1:])
