"""One linear gate. Only training graphs and camera tokens are read here."""
import numpy as np, json, hashlib,sys,gc
from stage5 import OUT,SCENES
from scalebatch import load_aligned
from route5 import FEATURES
from route5_train import solve,save
M=OUT/'metrics'
def labels(sc):
    p,f=load_aligned(sc,archive=True,gate='teacher')
    seeds=np.random.default_rng(19519).choice(p.n,60*32+256,replace=False)[:128]
    rows=[]
    for x in seeds:
        s=int(x)
        L=p.branch(s,False)[0];R=p.branch(s,True)[0]
        values=p.router.features(s,L,R)
        args=f.posterior(s)[:3]
        a=f._measure(L,*args);b=f._measure(R,*args)
        rows.append(dict(scene=sc,seed=s,local=a,relay=b,delta=b-a,**dict(zip(FEATURES,values))))
    print(sc,len(rows),flush=True)
    return rows
def fit(data):
    x=np.array([[z[k] for k in FEATURES] for z in data]);y=np.array([z['delta']for z in data])
    # Equal evidence mass for both directions. Preserve total mass and L2 penalty.
    raw=y.copy();total=np.abs(raw).sum()
    if '--unbalanced' not in sys.argv:
        for side in [raw>0,raw<0]:
            assert np.any(side)
            y[side]*=total/(2*np.abs(raw[side]).sum())
        assert abs(y.sum())<1.e-10 and abs(np.abs(y).sum()-total)<1.e-10
    w,b=solve(x,y)
    z=dict(features=list(FEATURES),W=w.tolist(),B=float(b),samples=len(data),balanced="--unbalanced" not in sys.argv,sha256=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest())
    save(M/'shared5_teacher.csv',data)
    (M/'shared5_weights.json').write_text(json.dumps(z,indent=2)+'\n')
    print(z)
if __name__=='__main__':
    rows=[]
    for sc in SCENES:
        rows+=labels(sc);gc.collect()
    assert len(rows)==1024
    fit(rows)
