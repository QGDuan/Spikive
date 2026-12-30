"""Density changes as reversible transactions. No test cameras or other fields."""
import gc,json,time,sys
from pathlib import Path
from fit20 import (base,setup,sha,job,live_render,cameras,load_views,SCENES,FIELDS,
                   zeros,build_rotation,arange,np,torch)
from train15 import matrix
from train16 import split,FRACTION
from data15 import ply
from lineage import protect_last
from export21 import cases,U16,digest,PATCH_COLS,J

BUDGET=48
C0=.28209479177387814
CULL=.05

def render(m,d,v,override=None):
    return live_render(d.cam[v],m,d.pipe,d.bg,override_color=override)['render']

def choose(m,d,views):
    # Axis-specific signed work of moving by one local sigma.
    n=len(m._xyz)
    p=m._xyz
    g=zeros(2,n,2)
    with torch.no_grad():
        basis=build_rotation(m._rotation)[:,:,:2].contiguous()*m.get_scaling[:,None,:]
    p.requires_grad_(True)
    for j,v in enumerate(views):
        err=render(m,d,v)-d.gt[v]
        grad=torch.autograd.grad(err.square().mean(),p)[0]
        g[j%2]+=(grad[:,:,None]*basis).sum(1)
        del err,grad
    p.requires_grad_(False)
    score,axis=(g[0]*g[1]).max(1)
    a=m.get_opacity[:,0]
    ok=(score>0)&(a*FRACTION>2./255)&(a<.5)
    k=min(n//BUDGET,int(ok.sum()))
    assert k>0 and g.isfinite().all()
    ids=torch.topk(score.masked_fill(~ok,-1),k).indices
    return ids,axis[ids],dict(eligible=int(ok.sum()),median_score=float(score[ids].median()))

def refine(m,d,views,lo,hi):
    # The adjoint differentiates fixed compositing weights, never frozen features.
    def adj(v,signal):
        c=torch.ones_like(m._xyz,requires_grad=True)
        y=render(m,d,v,c)
        return torch.autograd.grad(y,c,grad_outputs=signal.contiguous())[0]
    n=len(lo)
    a=m.get_opacity
    w=a[hi]/(a[lo]+a[hi])
    g=zeros(2,n,3)
    h=zeros(2,n,1)
    for j,v in enumerate(views):
        e=render(m,d,v).detach()-d.gt[v]
        r=adj(v,e)
        mass=adj(v,torch.ones_like(e))
        g[j%2]+=w*r[lo]+(w-1)*r[hi]
        h[j%2]+=w.square()*mass[lo,:1]+(w-1).square()*mass[hi,:1]
        del e,r,mass
    # Cross-view shrinkage of the sibling contrast. Full step only for agreeing folds.
    eps=torch.finfo(g.dtype).eps
    delta=-g/h.clamp_min(eps)
    den=delta.square().sum((0,2))
    rho=(2*(delta[0]*delta[1]).sum(1)/den.clamp_min(eps**2)).clamp(0,1)
    contrast=-rho[:,None]*g.sum(0)/h.sum(0).clamp_min(eps)
    before=m._features_dc[lo,0].clone()
    assert torch.equal(before,m._features_dc[hi,0])
    m._features_dc[lo,0]+=w*contrast/C0
    m._features_dc[hi,0]+=(w-1)*contrast/C0
    err=((1-w)*m._features_dc[lo,0]+w*m._features_dc[hi,0]-before).abs().max()
    assert err<2e-6 and contrast.isfinite().all()
    return dict(contrast_nonzero=int((rho>0).sum()),mean_rho=float(rho.mean()),
                contrast_max=float(contrast.abs().max()),rgb_dc_residual=float(err))

def run(s,t,d):
    tag=job(s,t)
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    views=cameras(s)[4]
    assert len(views)==15 and set(views)<=set(d.train) and not d.held
    m,ref=base(s,t)
    h,x=ply(U16/s/(t+'.ply'))
    roots=np.load(U16/s/(t+'.parent.npy'))
    x=matrix(x,m)
    original=digest(h,x)
    assert original==ref['results']['D19']['ply_sha']
    assert not m._semantic.requires_grad and ref['feature_sha']==sha(x[:,61:93])
    n=len(x)
    ids,axis,rec=choose(m,d,views)
    uid,stats=split(m,ids,axis)
    high=arange(len(ids))+n
    colors=refine(m,d,views,ids,high)
    p=m.get_opacity[:,0]
    remove=p<CULL
    permitted=protect_last(uid,remove,p,n)
    assert torch.equal(remove[n:],permitted[n:]) and not permitted[:n].any()
    assert bool((remove[ids]<=remove[n:]).all()) and not m._semantic.requires_grad
    mapping=uid.cpu().numpy().astype('<i4')
    merged=matrix(x[mapping],m)
    del m
    assert np.array_equal(merged[:,61:].view('<u4'),x[mapping,61:].view('<u4'))
    changed=torch.cat([ids,high]).cpu().numpy()
    proposal=dict(ids=mapping[n:],axis=axis.cpu().numpy().astype('u1'),
        new=merged[np.ix_(changed,PATCH_COLS)],remove=np.packbits(remove.cpu().numpy()),
        protect=np.packbits((remove&~permitted)[:n].cpu().numpy()))
    # Validate the patch by reconstructing every byte of the post-split field.
    y=x[mapping]
    y[np.ix_(changed,PATCH_COLS)]=proposal['new']
    assert sha(y)==sha(merged)
    del merged,y
    records={a:r for a,_,_,_,r in cases(s,t,h,x,roots,proposal)}
    f=J/'models'/tag
    np.savez_compressed(f.with_suffix('.npz'),**proposal)
    info=dict(scene=s,teacher=t,train=views,base=original,feature=ref['feature_sha'],
        payload_sha=sha(f.with_suffix('.npz').read_bytes()),results=records,
        script=sha(Path(__file__).read_bytes()),removed=int(remove.sum()),
        extinct=int(remove[:n].sum()),partial=int((~remove[ids]&remove[n:]).sum()),
        retracted=int(remove[n:].sum()),accepted=int((~remove[n:]).sum()),
        seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        **stats,**rec,**colors)
    f.with_suffix('.writing').write_text(json.dumps(info,indent=1))
    f.with_suffix('.writing').replace(f.with_suffix('.json'))
    print(tag,'split',len(ids),'removed',info['removed'],'extinct',info['extinct'],
           'retained pairs',info['accepted'],'time',round(info['seconds'],2),'peak MiB',round(info['peak_mib']),flush=True)

if __name__=='__main__':
    driver=setup()
    for s in SCENES:
        todo=[t for t in FIELDS if not (J/'models'/(job(s,t)+'.json')).exists()]
        if not todo: continue
        d=load_views(s,False)
        for t in todo:
            run(s,t,d)
            gc.collect()
        del d
        gc.collect()
        torch.cuda.empty_cache()
