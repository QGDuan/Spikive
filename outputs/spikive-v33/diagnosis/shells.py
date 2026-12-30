"""Geometry-only graph depth and observed token transfer from the frozen source.
No segmentation, mask, class, inferred membership or camera outside training enters."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
T=Path(__file__).resolve().parent;meta=T.parents[1]/'gsn-v35'
D=Path((_sp_data + '/gsn-v35/free/extra'))
s='d_kitchen'
load=lambda f:json.loads(f.read_bytes())
cam=load(meta/'metrics/plan.json')[s]['train']
raw_meta=load(meta/f'free/metrics/extraLayers/{s}.json')
obs=np.load(D/f'{s}.npz')['obs']
G=np.load(D/f'graph/{s}_sam2.npz')['g']
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12)
def hop(start,limit=6):
    used=np.zeros(len(G),bool);used[start]=True
    current=np.asarray([start])
    for h in range(1,limit+1):
        order=np.unique(G[current].ravel());current=order[~used[order]];used[current]=True
        yield current
ids=[39630,174137,214428]
shells={s:list(hop(s))for s in ids}
records=[]
for j,c in enumerate(cam):
    if max(obs[ids,j])<0:continue
    token=np.load(D/f'layers/{s}/V43_{c}.npy')
    assert hashlib.sha256(np.ascontiguousarray(token).tobytes()).hexdigest()==raw_meta['inputs'][str(c)]['V43']
    V=token.reshape(4096,-1).astype('f8');a=unit(V);b=unit(V-V.mean(0));bank=np.maximum(b@b.T,0.)**2
    r=unit(bank-bank.mean(1,keepdims=True))
    for seed in ids:
        if obs[seed,j]<0:continue
        index=obs[seed,j]%4096
        seen=np.array([index])
        for h,z in enumerate(shells[seed],start=1):
            points=obs[z,j];full=points[points>=0]%4096
            unique=np.setdiff1d(full,[index])
            cells=np.setdiff1d(full,seen)
            seen=np.union1d(seen,cells)
            row=dict(seed=seed,camera=c,hop=h,gaussians=len(z),n=len(full),unique=len(unique),new=len(cells))
            for name,mat in [('native',a),('centered',b),('response',r)]:
                for group,key in [(unique,'independent'),(cells,'novel'),(full,'all')]:
                    u=(mat[group]@mat[index])if len(group)else np.empty(0)
                    row[f'{name}_{key}']=u.mean()if len(u)else np.nan
            records.append(row)
f=pd.DataFrame(records)
f.to_csv(T/'shells.csv',index=False)
print(f.groupby(['seed','hop'])[['n','unique','new','native_independent','native_novel','response_independent','response_novel','response_all']].mean().round(3).to_string())

