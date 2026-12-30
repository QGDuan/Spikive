"""Supplementary constrained reprojection of one long continuation.

The freely optimized state is always kept and scored separately.
"""
from pathlib import Path
import json
import numpy as np
import torch
from fit20 import base,load_views,cameras,setup,sha,build_rotation
from train15 import matrix,save,ply
from train16 import moments,split
from branches21 import refine,CULL
from native_archive import S,T,SOURCES,NEW,raw
from export21 import J,U16,digest

def select(m,evolved,uid):
    """Principal tangent coordinate of weighted terminal spread in the original local chart."""
    n=len(m._xyz)
    frame=build_rotation(m._rotation)[:,:,:2]
    dp=evolved[:,:3]-m._xyz[uid]
    z=(frame[uid]*dp[:,:,None]).sum(1)/m.get_scaling[uid]
    w=evolved[:,54].sigmoid()*torch.exp(evolved[:,55:57].sum(1))
    def sum_to_roots(v):
        return v.new_zeros(n,*v.shape[1:]).index_add_(0,uid,v)
    total=sum_to_roots(w).clamp_min(torch.finfo(z.dtype).tiny)
    ctr=sum_to_roots(w[:,None]*z)/total[:,None]
    var=sum_to_roots(w[:,None]*(z-ctr[uid]).square())/total[:,None]
    value,axis=var.max(1)
    assert var.isfinite().all()
    branches=torch.bincount(uid,minlength=n)
    assert int(branches.min())>0
    l,r,*_=moments(m.get_opacity[:,0])
    possible=(branches>1)&(value>0)
    keep=possible&(l>=CULL)&(r>=CULL)&(l<1)&(r<1)
    ids=torch.where(keep)[0]
    stats=dict(multi=int((branches>1).sum()),nonzero=int(possible.sum()),
               median_children=float(branches.float().median()),max_children=int(branches.max()),
               median_variance=float(value[keep].median()),restored=n-len(ids))
    return ids,axis[ids],stats

def run():
    _,x,uid=raw('Protected30')
    m,ref=base(S,T)
    h,b=ply(U16/S/(T+'.ply'))
    ix=torch.tensor(uid,device='cuda').long()
    assert np.array_equal(x[:,61:93].view('u4'),b[uid,61:93].view('u4'))
    assert digest(h,matrix(b,m))==ref['results']['D19']['ply_sha']
    rows=torch.tensor(x[:,:61],device='cuda')
    ids,axis,stats=select(m,rows,ix)
    d=load_views(S,False)
    views=cameras(S)[4]
    assert len(views)==15 and set(views)<=set(d.train) and not d.held
    origin,rec=split(m,ids,axis)
    right=torch.arange(len(ids),device='cuda')+len(b)
    color=refine(m,d,views,ids,right)
    mapping=origin.cpu().numpy().astype('i4')
    out=matrix(b[mapping],m)
    assert np.array_equal(out[:,61:].view('u4'),b[mapping,61:].view('u4'))
    assert (m.get_opacity[right,0]>=CULL-1.e-6).all()
    roots=np.load(U16/S/(T+'.parent.npy'))
    target=SOURCES['Projected30']
    target.mkdir(exist_ok=True,parents=True)
    info=save(target,S,T,h,out,roots[mapping],dict(arm='Projected30',u16_index=sha(mapping)))
    np.save(target/S/(T+'.u16.npy'),mapping)
    source=json.loads((SOURCES['Protected30']/S/(T+'.json')).read_text())
    log=dict(scene=S,teacher=T,base=ref['results']['D19']['ply_sha'],final=source['ply_sha'],
             export=info,train=views,script=sha(Path(__file__).read_bytes()),
             uid=sha(ids.cpu().numpy()),axis=sha(axis.cpu().numpy()),**stats,**rec,**color)
    (NEW/'projection.json').write_text(json.dumps(log,indent=1))
    print(log)

if __name__=='__main__':
    driver=setup()
    run()
