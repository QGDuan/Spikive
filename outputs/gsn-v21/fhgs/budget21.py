"""Direct full-frame reference using the project's current GaussianModel,
LossComputer, DensificationController and default Adam rates. Does not use the
stochastic ray continuation kernel. Uses only a field's own 15 labeled train views.
Writes compact measurements. Optional output PLYs require a separate destination.
"""
import argparse,yaml,sys
from types import SimpleNamespace
from fit20 import *
from fit19 import target
from lineage import FamilyLedger
from budget import FamilyBudget
from train15 import order_of
from utils.training import _ssim
from core.optimization.losses import LossComputer
from core.optimization.densification import DensificationController

def get_data(s,t):
    """Read all own train-basis feature grids and verify the V19 input digests."""
    plan=json.loads((Z/'fhgs/metrics'/f'{job(s,t)}.json').read_text())
    assert plan['views']==cameras(s)[4]
    x={}
    for v in plan['views']:
        p=R/f'grids32/{t}/{s}/{v}.npy'
        a=np.load(p)
        assert sha(a)==plan['grids'][str(v)],p
        x[v]=torch.tensor(a,device='cuda').float()
    return x,plan

def measurements(model,d):
    with torch.no_grad():
        frames={}
        for v in d.held:
            out=live_render(d.cam[v],model,d.pipe,d.bg)
            z=out['render'].clamp(0,1)
            e=z-d.gt[v]
            stat=torch.stack([-10*e.square().mean().log10(),_ssim(z,d.gt[v],d.window,11,3),
                              out['rend_alpha'].mean(),(out['rend_alpha']>=.5).float().mean()]).tolist()
            frames[v]=dict(zip(['psnr','ssim','alpha','coverage'],stat))
        return frames

def train(s,t,outdir,args):
    torch.manual_seed(2640)
    cfg=yaml.safe_load((NATIVE/'config/default.yaml').read_text())['gs']
    opt=cfg['optimization']
    steps=opt['iterations']
    assert 1<=args.until<=steps
    loss=LossComputer(opt['lambda_dssim'],opt['lambda_dist'],opt['lambda_normal'])
    policy=DensificationController(white_background=cfg['model']['white_background'],**{
        k:opt[k] for k in ('densify_until_iter','densify_from_iter','densification_interval',
                          'opacity_reset_interval','densify_grad_threshold','opacity_cull')})
    torch.cuda.reset_peak_memory_stats()
    grid,plan=get_data(s,t)
    data=load_views(s,False)
    m,ref=base(s,t)
    assert sha(m._semantic.cpu().numpy())==plan['feature']==ref['feature_sha']
    assert set(grid)<=set(data.train) and not data.held
    coords=torch.stack([data.cam[v].camera_center for v in grid])
    extent=float((coords-coords.mean(0)).norm(dim=1).max())*1.1
    anchor=m._semantic.detach().clone()
    ledger=FamilyLedger(m)
    budget=FamilyBudget(m)
    for k in PARAMS:
        getattr(m,k).requires_grad_(True)
    m.max_radii2D=zeros(m.num_points)
    m.setup_optimizer(opt,extent)
    schedule=order_of(list(grid),args.until,0)
    name=job(s,t)
    progress=outdir/f'{name}.csv'
    meta=outdir/f'{name}.json'
    assert not meta.exists() and not progress.exists()
    rows=[]
    traces=[]
    def count(key,fn):
        def wrapped(*p,**kw):
            n=m.num_points
            r=fn(*p,**kw)
            traces.append((key,n,m.num_points))
            return r
        return wrapped
    for key in ('densify_and_clone','densify_and_split','prune_points','reset_opacity'):
        setattr(m,key,count(key,getattr(m,key)))
    checks={}
    start=time.monotonic()
    sec=0
    for k,v in enumerate(schedule,1):
        before=m.num_points
        m.update_learning_rate(k)
        if k%1000==0:m.oneupSHdegree()
        cam=data.cam[v]
        cam._semantic_cuda_cache=target(grid[v],data.gt[v])
        out=live_render(cam,m,data.pipe,data.bg)
        assert out['semantic'].data_ptr()==cam._semantic_cuda_cache.data_ptr()
        terms=loss(out,SimpleNamespace(gt_image_cuda=lambda:data.gt[v]),k)
        value=terms['total']
        value.backward()
        traces.clear()
        with torch.no_grad():
            if not args.fixed:policy.step(k,m,out,extent)
            if k<steps:
                m.optimizer.step()
                m.optimizer.zero_grad(set_to_none=True)
            report=k==1 or k%100==0 or k==args.until
            usage=budget.project(m,ledger.uid,report)
            if report:
                val=float(value)
                assert math.isfinite(val) and m.num_points>0
                assert not m._semantic.requires_grad and torch.equal(m._semantic,anchor[ledger.uid])
                cl=sum(b-a for op,a,b in traces if op=='densify_and_clone')
                sp=sum(b-a for op,a,b in traces if op=='densify_and_split')
                dropped=before+cl+sp-m.num_points
                reset=int(any(op=='reset_opacity'for op,_,_ in traces))
                rows.append(dict(step=k,view=v,total=val,rgb=terms['rgb'].item(),feature=terms['feature_gt'].item()+terms['feature_cf'].item(),
                   **usage,saved=ledger.saved,deletions=ledger.proposed,appended=ledger.appended,live_uids=ledger.n,n_in=before,n_out=m.num_points,cloned=cl,split_parents=sp,pruned=dropped,reset=reset,
                   alpha=out['rend_alpha'].mean().item(),peak_alpha=m.get_opacity.max().item(),low=int((m.get_opacity<.05).sum()),
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/MIB,seconds=time.monotonic()-start-sec))
                dump(progress,rows)
                print(name,rows[-1],flush=True)
        cam._semantic_cuda_cache=cam._semantic_cpu
        del out,terms,value
        if k in (15000,) and args.save:
            from data15 import ply,save
            from train15 import matrix
            hh,xx=ply(Path('/dev/shm/gsn18/ply')/s/f'{t}.ply')
            jj=ledger.uid.cpu().numpy().astype('i4')
            save(outdir/f'k{k}',s,t,hh,matrix(xx[jj],m),jj)
            del xx,jj
        if k in (500,600,3000,3100,7000,15000,args.until) and args.measure:
            before_eval=time.monotonic()
            held=load_views(s,True)
            assert set(held.held).isdisjoint(grid)
            checks[k]=measurements(m,held)
            if k==15000:
                interim=dict(budget=sha(Path('budget.py').read_bytes()),script=sha(Path(__file__).read_bytes()),
                    config=opt,train=list(grid),train_grids=plan['grids'],separate_measurements=checks,
                    initial_feature=sha(anchor.cpu().numpy()),source=ref['results']['D19']['ply_sha'],
                    trajectory=sha(progress.read_bytes()),steps=k,extent=extent,scene=s,teacher=t)
                (outdir/'interim.json').write_text(json.dumps(interim,indent=1))
            del held
            sec+=time.monotonic()-before_eval
    ledger.validate()
    mapping=ledger.uid.cpu().numpy().astype('i4')
    # No precomputed object classes and no transfer of foreign model features.
    record=dict(budget=sha(Path('budget.py').read_bytes()),scene=s,teacher=t,identity=sha(Path('lineage.py').read_bytes()),source=ref['results']['D19']['ply_sha'],steps=args.until,
        position_lr_init=opt['position_lr_init'],train=list(grid),train_grids=plan['grids'],config=opt,
        extent=extent,initial_feature=sha(anchor.cpu().numpy()),parent=sha(mapping),
        final_feature=sha(m._semantic.cpu().numpy()),separate_measurements=checks,
        script=sha(Path(__file__).read_bytes()),trajectory=sha(progress.read_bytes()),fixed=args.fixed)
    if args.save:
        from data15 import ply,save
        from train15 import matrix
        f=Path('/dev/shm/gsn18/ply')/s/f'{t}.ply'
        h,x=ply(f)
        a=matrix(x[mapping],m)
        assert sha(a[:,61:93])==record['final_feature']
        record['export']=save(outdir/'ply',s,t,h,a,mapping)
    meta.write_text(json.dumps(record,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--until',type=int,default=30000)
    p.add_argument('--scene',nargs='+',choices=SCENES,default=SCENES)
    p.add_argument('--teacher',nargs='+',choices=FIELDS,default=FIELDS)
    p.add_argument('--save',action='store_true')
    p.add_argument('--measure',action='store_true')
    p.add_argument('--fixed',action='store_true')
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--limit',type=int,default=7800,help='allocator limit in MiB')
    args=p.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(args.limit*MIB/torch.cuda.get_device_properties(0).total_memory)
    for s in args.scene:
        for t in args.teacher:
            train(s,t,args.dest,args)
            gc.collect()
            torch.cuda.empty_cache()
