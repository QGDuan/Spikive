"""Regrow each circuit in isolation at FHGS checkpoints. Don't reuse GS IDs across snapshots."""
import json,time,sys,os,shutil
from pathlib import Path
from score_rbf import RUN,OUT,LAB,ground_truth,cases,setup_device,Renderer,score,save,PAIRS,getimage
from projection_check import paint
from native import Fast
from fit import Evidence
from ablate import sparse,adapt
from neural import pick,weights
import context, joint_rbf, profiles, compile_rbf, sprout, support_rbf, candidates, relay_engine,focus_engine
from rbf_engine import Packed
from field_rbf import *
from bench import FastReadout,native as fastvote
from plyfile import PlyData
from common import engine
def link(target,source):
    if not target.exists():target.symlink_to(source.resolve())
def solve_radius(sc,loc):
    # Use exactly the same positives as for the independent fits.
    C=Context(sc);n=C.n
    a=np.sort(np.random.default_rng(97).choice(n,8192,replace=False))
    x=torch.as_tensor(np.load(loc/'models'/f'{sc}.npz')['xyz'],device='cuda')
    tables=list(index(C,a));J=torch.as_tensor(a,device='cuda')
    r=[];p=[]
    for s in torch.arange(n,device=x.device).split(512):
        truth=teacher(tables,s,J)
        d=(x[J][None]-x[s,None]).norm(dim=2)
        r.append(radius(d,truth).cpu().numpy());p.append(truth.sum(1).cpu().numpy())
    np.savez(loc/'models'/f'{sc}_split.npz',r=np.concatenate(r),p=np.concatenate(p).astype('<u2'))
def circuit(sc,path):
    loc=path/'net';model=loc/'models';tokens=loc/'tokens'
    for sub in ['tokens','metrics','models','scenes']:(loc/sub).mkdir(exist_ok=True,parents=True)
    link(tokens/f'{sc}.bin',path/'tokens.bin')
    link(model/f'{sc}.npz',path/'obs/scene.npz')
    link(loc/'metrics/gates.json',LAB/'metrics/gates.json')
    (loc/"scenes"/sc).mkdir(exist_ok=True)
    link(loc/"scenes"/sc/"data",path/"data")
    import bench
    context.DATA=tokens;bench.DATA=tokens
    for mod in [joint_rbf,profiles,compile_rbf,sprout,support_rbf,candidates,relay_engine,focus_engine]:
        mod.OUT=loc;mod.OLD=loc;mod.CACHE=loc;mod.RUN=loc
    relay_engine.LAB=loc
    if not (loc/'ready').exists():
        solve_radius(sc,loc)
        joint=joint_rbf.joint(sc)
        save(loc/'metrics/joint.csv',[joint])
        support_rbf.stats(sc);candidates.compute(sc)
        z=profiles.Profiles(sc)
        w=np.where(z.links(.7,.75),.54,z.local_w())
        z.write('rbf',w)
        a,b,links=sprout.grow(sc,z)
        sprout.attach(z,a,b,links,z.contextual(),'relay')
        np.rint(z.trust*255).astype('u1').tofile(model/f'{sc}_trust.bin')
        (loc/f'{sc}_edges.npz').unlink()
        (loc/'ready').write_text('ok')
    field=np.load(model/f'{sc}_field.npz')
    xyz=np.load(model/f'{sc}.npz')['xyz']
    (loc/'images').mkdir(exist_ok=True)
    obs=FastReadout(sc,fastvote())
    assert int.from_bytes(obs.buf[:4],"little")==obs.n==len(xyz)
    pulsePars=weights(json.loads((LAB/'metrics/gates.json').read_text()),'pulse',sc)
    def local(name):
        ev=Evidence(path/'data',name);p=ev.score('votes');th=adapt(ev,p)
        w=np.where(p>=.75,p+.14,np.where(p>=.55,.375+.625*(p-.55),0.))
        return Fast(sparse(ev,w,th,0.))
    graphs={'near':local('knn'),'pulse':local('ray'),'rbf':Packed(model/f'{sc}_rbf.bin'),
            'relay':relay_engine.Relay(sc,*relay_engine.TESTS['relay'])}
    def query(seed):
        if seed<0:return {k:np.empty(0,'i4') for k in [*graphs,'global','pulse_gate']}
        a={k:net.click(seed)[0] for k,net in graphs.items()}
        gg=obs.predict(seed)
        a['global']=np.flatnonzero(gg[0]).astype('i4')
        a['pulse_gate']=pick(a['pulse'],gg,pulsePars)[0]
        return a
    return query
def imstats(R,sc,t):
    a=R.photo(t)
    b=getimage(RUN/'scenes'/sc,t).astype('f4')/255.
    return -10*np.log10(np.mean((a-b)**2))
@torch.no_grad()
def run(sc,step,version='fixed'):
    driver=setup_device();start=time.perf_counter()
    base=RUN/'rbf/long'/version/sc
    path=base/'samples'/str(step)
    assert (path/'DONE').exists()
    assert not (path/'net/scenes'/sc).is_symlink() or (path/'net/scenes'/sc).resolve()==path.resolve()
    R=Renderer(path)
    if version.startswith(('fixed','repeat')):
        import non_diff_mechanism
        assert str(RUN/'corrected') in non_diff_mechanism._C.__file__
    root=RUN/'scenes'/sc
    labels=list(ground_truth(root,R))
    tests=[z for z in cases(True) if z['scene']==sc]
    src=tests[0]['src'];pickmap=np.load(path/'obs'/f'pick{src}.npz')['ids']
    quality={t:imstats(R,sc,t) for t in labels[0][-1]}
    print('camera PSNR',quality)
    query=circuit(sc,path);rows=[]
    n=len(R.rgb);f=np.ascontiguousarray(np.load(path/'obs/scene.npz')['f'])
    nf=len(np.unique(f.view(('V',f.itemsize*f.shape[1]))))
    media=RUN/'rbf/long'/version/'visuals';media.mkdir(exist_ok=True)
    for sample in tests:
        idx=sample['idx'];name,size,env,maps=labels[idx]
        old=sample['seed'];x,y=sample['x'],sample['y'];seed=int(pickmap[y,x])
        methods=query(seed)
        for t,(gt,neg) in maps.items():
            frame={}
            for k,ids in methods.items():
                raw,alpha,err=paint(R,t,ids)
                hard=raw>=.5
                norm=(alpha>.05)&(raw>=.5*alpha)
                assert np.all(np.isfinite(raw)) and err<=1e-5
                rows.append(dict(scene=sc,variant=version,step=step,neurons=n,unique_f=nf,name=name,size=size,
                  idx=idx,click=sample['click'],x=x,y=y,oldseed=old,seed=seed,view=t,source=t==src,method=k,n=len(ids),psnr=float(quality[t]),
                  a_scene=alpha.mean(),a_gt=alpha[gt].mean(),coverage=(alpha[gt]>=.5).mean(),bleed=int((hard&neg).sum()) if neg is not None else '',
                  norm_iou=score(norm,gt)['iou'],**score(hard,gt)))
                if k in ('relay','pulse') and sample['click']==0:
                    frame[k]=hard;frame[k+'_norm']=norm
            if frame:np.savez_compressed(media/f'{sc}_{step}_{idx}_{t}.npz',**frame,alpha=np.rint(255*alpha).clip(0,255).astype('u1'))
    save(OUT/'metrics'/f'long_{version}_{sc}_{step}.csv',rows)
    print(sc,step,n,nf,len(rows),'time',time.perf_counter()-start,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
