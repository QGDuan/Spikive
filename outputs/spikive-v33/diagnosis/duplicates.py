"""Shared-token collision control. Only the three historical train-address probes are referenced."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json
T=Path(__file__).resolve().parent
base=T.parents[1]/'gsn-v35'
D=Path((_sp_data + '/gsn-v35/free/extra'))
s='d_kitchen'
def load(path):return json.loads(path.read_bytes())
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
cameras=load(base/'metrics/plan.json')[s]['train']
meta=load(base/f'free/metrics/extraLayers/{s}.json')
codes=np.load(D/f'{s}.npz')['obs']
graph=np.load(D/f'graph/{s}_sam2.npz')['g']
IDs=[39630,174137,214428]
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12)
def grow(i,n):
    frontier=np.array([i])
    for _ in range(n):frontier=np.unique(graph[frontier].ravel())
    return frontier
rows=[]
for v,cam in enumerate(cameras):
    idx=codes[IDs,v]
    if not (idx>=0).sum()>=2:continue
    bank=np.load(D/f'layers/{s}/V43_{cam}.npy',allow_pickle=False)
    assert sha(bank)==meta['inputs'][str(cam)]['V43']
    raw=bank.reshape(4096,-1).astype('f8')
    direct=unit(raw)
    x=unit(raw-raw.mean(0))
    responses=unit(np.maximum(x@x.T,0.)**2-(np.maximum(x@x.T,0.)**2).mean(1,keepdims=True))
    for seed in IDs:
        for peer in IDs:
            if seed==peer:continue
            a,b=codes[[seed,peer],v]
            if a<0 or b<0:continue
            i=a%4096;j=b%4096
            for d in [1,2,3]:
                support=codes[grow(seed,d),v]
                support=support[support>=0]
                idx=np.setdiff1d(support,[a,b])%4096
                record=dict(seed=seed,peer=peer,cam=cam,v=v,depth=d,n=len(support),copy=int((support==a).sum()),distinct=len(idx))
                for label,m in [('native',direct),('dc',x),('response',responses)]:
                    m1=m[idx]@m[i];m2=m[idx]@m[j]
                    record[label+'_gap']=float((m1-m2).mean())if len(idx)else np.nan
                rows.append(record)
frame=pd.DataFrame(rows)
frame.to_csv(T/'historical-independent.csv',index=False)
f=frame[frame.peer.ne(214428)&frame.seed.ne(214428)]
print(f.groupby(['seed','depth']).agg({'v':'size','n':'sum','copy':'sum','distinct':'sum','native_gap':'mean','dc_gap':'mean','response_gap':'mean'}).round(3))
print(f[f.depth==1].round(3).to_string(index=False))

