"""Read-only counterfactual: how consistent is a single teacher sample on a track?
The held-out vector is never an input to the medoid selection. The original PLY
is read only for the descriptive frozen-feature diagnostic. No replacement PLY.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib,csv
import numpy as np
from pathlib import Path
import torch
from plyfile import PlyData
from input5_geometry import workspace,M,SCENES
def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(norm,1.e-10),norm[...,0]>1.e-10

def compare(X):
    """X: tracks by views by channel, normalized; one true input per view."""
    n,l,c=X.shape
    assert l>=3
    sim=np.clip(X@X.transpose(0,2,1),-1.,1.)
    k=np.arange(l)
    sim[:,k,k]=0.
    avg=sim.sum(-1)/(l-1)
    # For held out view i, score each possible representative r only on
    # its agreement with peers visible in the other l-1 views (excluding r).
    # Explicitly exclude the held-out row AND column from every reduction.
    # Report expected score under a uniform tie break, important for triplets.
    fit=np.full_like(sim,-np.inf)
    for i in k:
        others=k[k!=i]
        fit[:,i,others]=sim[:,others][:,:,others].sum(-1)
    tie=np.isclose(fit,fit.max(-1,keepdims=True),rtol=0,atol=1.e-10)
    score=(tie*sim).sum(-1)/tie.sum(-1)
    assert not np.any(tie[:,k,k])
    return avg,score,tie
def study(sc):
    p=workspace(sc); d=np.load(M/f'input5_{sc}.npz')
    pids=d['pids'];n=len(pids)
    pl=p/'points3d_with_features.ply'
    check=hashlib.sha256(pl.read_bytes()).hexdigest()
    v=PlyData.read(pl)['vertex'].data
    assert len(v)==n and np.abs(np.stack([v[k]for k in 'xyz'],1)-d['xyz']).max()<1.e-3
    original=np.stack([v[f'semantic_{k}'] for k in range(32)],1)
    key=np.argsort(pids);ids=key[np.searchsorted(pids[key],d['track'])]
    assert np.array_equal(pids[ids],d['track'])
    x=np.zeros((len(ids),32),'f4')
    stamps=d['exposure'];groups=np.repeat(stamps,np.diff(d['ptr']))
    uv=d['uv'].astype('i8')
    for j,stem in enumerate(d['names']):
        s=slice(*d['ptr'][j:j+2]);f=torch.load(p/f'semantics/{stem}.pt',weights_only=True,map_location='cpu',mmap=True)
        assert tuple(f.shape[1:])==tuple(d['dim'][j,::-1])
        x[s]=f[:,uv[s,1],uv[s,0]].T.numpy()
        del f
    assert np.isfinite(x).all()
    exact=(original[ids]==x).all(1)
    # The project exports ASCII features to six decimal places.
    rounded=np.max(np.abs(original[ids]-x),axis=1)<=5.7e-7
    f,fok=unit(original);x,ok=unit(x)
    frozen=(x*f[ids]).sum(1)
    valid=ok&fok[ids]
    same=np.bincount(ids[exact],minlength=n)>0
    assert len(np.unique(stamps))==len(stamps),'group virtual projections before comparing tracks'
    # Same track may have several keypoints in one photo. Retain the first
    # available positive-norm sample in file order, never score it twice.
    groupid=np.repeat(np.arange(len(stamps)),np.diff(d['ptr']))
    good=np.flatnonzero(ok)
    _,index=np.unique(ids[good]*len(stamps)+groupid[good],return_index=True)
    order=good[index]
    length=np.bincount(ids[order],minlength=n)
    ptr=np.r_[0,length.cumsum()]
    pool=[]
    for l in np.unique(length[length>=3]):
        ti=np.flatnonzero(length==l)
        m=ptr[ti,None]+np.arange(l)
        ix=order[m]
        g=groups[ix]
        assert not (np.sort(g,1)[:,1:]==np.sort(g,1)[:,:-1]).any()
        avg,score,representative=compare(x[ix].astype('f8'))
        assert np.allclose(avg,score,atol=1.e-5) if l==3 else True
        pool.append(np.stack([avg,score,np.full_like(avg,l)],axis=-1).reshape(-1,3))
    a=np.concatenate(pool);b,c,l=a.T
    assert hashlib.sha256(pl.read_bytes()).hexdigest()==check
    rec=dict(scene=sc,init_points=n,observations=len(x),valid_teacher=int(ok.sum()),
          distinct_views=len(order),exact_observed=int(same.sum()),roundtrip_observed=len(np.unique(ids[rounded])),nonzero_frozen=int(fok.sum()),
          initial_cosine=float(frozen[valid].mean()),frozen_under85=float((frozen[valid]<.85).mean()),
          heldout=len(b),uniform_expected=float(b.mean()),medoid=float(c.mean()),gain=float((c-b).mean()),
          heldout_ge4=int((l>=4).sum()),uniform_ge4=float(b[l>=4].mean()),medoid_ge4=float(c[l>=4].mean()),input_sha=check)
    return rec
def run():
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(study,[s for s in SCENES if s!='scan24']))
    with (M/'track5.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(results[0]));w.writeheader();w.writerows(results)
    for r in results:print(r['scene'],r['heldout'],r['uniform_expected'],r['medoid'],r['frozen_under85'])
    print('weighted',sum(r['heldout'] for r in results),
        *[np.average([r[k] for r in results],weights=[r['heldout']for r in results]) for k in ('uniform_expected','medoid')])
if __name__=='__main__':run()
