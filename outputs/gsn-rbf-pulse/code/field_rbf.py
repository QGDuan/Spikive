"""Per-source continuous, directional synapses. No evaluation queries or images."""
from pathlib import Path
import sys,time,csv
import numpy as np
import torch
from harmonic import sh,unit,OLD
from grow import Context,index
from shells import radius,teacher,solve
OUT=Path(__file__).resolve().parents[1]
SCENES=['scan97','scan24','bonsai','room','horse','lounge','truck','garden']
def kernel(u):
    g=torch.exp(-.5*((u[...,None]-torch.arange(5,device=u.device)*.36)/.225)**2)
    return g/g.sum(-1,keepdim=True).clamp_min(1e-12)
def envelope(u):
    a=((1.65-u)/.30).clamp(0,1)
    return a*a*(3.-2.*a)
def predict(c,Y,g,env):
    v=(Y@c.transpose(1,2))
    return ((v*g).sum(-1)*env).clamp(0,1)
def batch(x,S,J,tables):
    truth=teacher(tables,S,J)
    diff=x[J][None]-x[S,None]
    dist=diff.norm(dim=-1)
    Y=sh(unit(diff),2)
    r=radius(dist,truth)
    u=dist/r
    env=envelope(u)*(dist>1.e-8)
    g=kernel(u)*env[:,:,None]
    # Partition of unity weighting. Five 9x9 systems, one independent angular fit per radial channel.
    c=torch.stack([solve(Y,f,truth,2) for f in g.unbind(2)],1)
    a=(g*truth[:,:,None]).sum(1)/g.sum(1).clamp_min(.0005)
    return dict(r=r,p=truth.sum(1),c=c.half(),iso=a.half())
@torch.no_grad()
def train(name,count=8192,bs=512):
    start=time.perf_counter()
    C=Context(name);n=C.n
    x=torch.as_tensor(np.load(OLD/'models'/f'{name}.npz')['xyz'],device='cuda')
    j=np.sort(np.random.default_rng(97).choice(n,min(n,count),replace=False))
    tables=list(index(C,j));J=torch.as_tensor(j,device=x.device)
    split=torch.arange(n,device=x.device).split(bs)
    acc=[]
    for i,s in enumerate(split):
        acc.append({k:v.cpu().numpy() for k,v in batch(x,s,J,tables).items()})
        if i==8:print(name,'estimated',round((time.perf_counter()-start)*len(split)/9,2),'seconds',flush=True)
    model={k:np.concatenate([a[k] for a in acc]) for k in acc[0]}
    model['p']=model['p'].astype('<u2')
    assert all(np.isfinite(v).all() for v in model.values())
    np.savez(OUT/'models'/f'{name}_field.npz',**model)
    fit_time=time.perf_counter()-start
    j2=np.sort(np.random.default_rng(79).choice(np.setdiff1d(np.arange(n),j),min(n-len(j),count),replace=False))
    assert not np.intersect1d(j,j2).size
    tables=list(index(C,j2));J=torch.as_tensor(j2,device=x.device)
    acc=[]
    for s in split:
        y=teacher(tables,s,J)
        v=x[J][None]-x[s,None]
        d=v.norm(dim=2)
        take=lambda k:torch.as_tensor(model[k][int(s[0]):int(s[-1])+1],device=x.device,dtype=torch.float32)
        u=d/take('r')
        e=envelope(u)*(d>1.e-8)
        g=kernel(u)
        a=predict(take('c'),sh(unit(v),2),g,e)
        b=(g*take('iso')[:,None,:]).sum(2)*e
        vals=[y.sum(1)]
        for prob in [a,b]:
            ok=prob>=.5
            vals.extend([(y&ok).sum(1),(y|ok).sum(1),ok.sum(1)])
        acc.append(torch.stack(vals,1).cpu().numpy().astype('u2'))
    val=np.concatenate(acc)
    np.save(OUT/'metrics'/f'{name}_holdout.npy',val)
    y,tp,un,npred,t0,u0,n0=val.sum(0)
    return dict(scene=name,n=n,train_n=len(j),val_n=len(j2),fit_s=fit_time,validate_s=time.perf_counter()-start-fit_time,
                teacher_hits=y,rbf_sh_tp=tp,rbf_sh_union=un,rbf_sh_iou=tp/un,radial_iou=t0/u0,rbf_sh_precision=tp/npred,rbf_sh_recall=tp/y,
                supported=float((model['p']>=3).mean()))
if __name__=='__main__':
    res=[]
    for sc in sys.argv[1:] or SCENES:
        a=train(sc);res.append(a);print(a,flush=True)
        with (OUT/'metrics/fit.csv').open('w') as f:
            w=csv.DictWriter(f,list(a));w.writeheader();w.writerows(res)
