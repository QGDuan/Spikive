"""Fit a contact-conditioned additive voltage correction on a single frozen source.
No images, masks, click coordinates, evaluation labels, other teachers or downstream ids.
"""
import os, json, time, argparse, numpy as np
from pathlib import Path
import torch
import contacts16 as c
B=Path(os.environ['B17'])
DIR=Path(__file__).resolve().parent
c.LIVE=Path(os.environ['RAM17'])/'ply'
K=2048
def own(sc,t):
    tag=c.job(sc,t)
    cs,raw,src=c.inputs(sc,t)
    z,m,u,v=c.samples(sc,t,cs,raw,src)
    path=c.Z/'compact/spread'/tag
    proof=c.meta(path)
    with np.load(path.with_suffix('.npz'))as data:
        w=data['gain']
        assert np.array_equal(z,data['codes']) and proof['idx']==c.sha(z)
    assert c.sha(w)==proof['W'] and proof['src']==src
    assert c.sha(u.cpu().numpy())==proof['contacts'] and c.sha(v.cpu().numpy())==proof['energy']
    return z,m,u,v,c.tensor(w)/255,proof
def similarity(a,m):
    # Diagonal zeroed => the pair itself is absent from the numerator of the
    # inner products. Remove the two off-diagonal terms from the denominators too.
    def cavity(a):
        q=a*m.sqrt()
        g=q@q.T
        off=(g.diagonal()[:,None]-q.square()).clamp_min(0.)
        return (g/(off*off.T).clamp_min(torch.finfo(q.dtype).eps).sqrt()).clamp(0,1)
    w=a.clone()
    w.fill_diagonal_(0)
    h=(cavity(w)*cavity(w.T)).sqrt()
    h.fill_diagonal_(0)
    return h
def groups(p,n):
    return (p*n).long().clamp(0,n-1)
def odds(a,b):
    # Jeffreys 1/2 correction for both outcomes. The mass unit is one
    # average-sized directed pair across all repeats.
    return np.log(.5+a)-np.log(.5+b)
def fit(sc,t,names,targets):
    start=time.monotonic()
    tag=c.job(sc,t)
    z,m,u,v,w,proof=own(sc,t)
    n=len(u)
    # A fixed common grid in the two natural [0,1] variables.
    k=16
    table=np.zeros((6,k*k),dtype=np.float64)
    m0=m/(m.sum()/(m>0).sum())
    mass=m0[:,None]*m0/n
    mass.fill_diagonal_(0)
    for r in range(n):
        a=((u.sum(0)-u[r])/(n-1)).clamp(0,1)
        h=similarity(a,m)
        keep=(a>0)&(mass>0)
        flat=keep.flatten().nonzero(as_tuple=True)[0]
        def take(x):return x.view(-1)[flat]
        ix=(groups(take(a),k)*k+groups(take(h),k)).cpu().numpy()
        weight=take(mass)
        y=take(u[r]).clamp(0,1);v2=take(v[r]).clamp(0,1);p=take(a)
        for i,x in enumerate((y,1-y,p,1-p,v2,(1-2*y+v2).clamp_min(0))):
            table[i]+=np.bincount(ix,(x*weight).cpu().numpy(),minlength=k*k)
    y,b,p,q,v2,w2=table
    def row(x):return np.repeat(x.reshape(k,k).sum(1),k)
    corr=odds(y,b)-odds(p,q)
    co=odds(y,b)-odds(row(y),row(b))
    both=odds(v2,w2)-2*odds(p,q)
    pair=odds(v2,w2)-odds(row(v2),row(w2))
    t0=table.reshape(6,k,k).sum(1)
    prior=odds(t0[0],t0[1])-odds(t0[0].sum(),t0[1].sum())
    repeat=odds(v2,(y-v2).clip(0))-odds(row(v2),row((y-v2).clip(0)))
    a=u.mean(0)
    h=similarity(a,m)
    ix=groups(a,k)*k+groups(h,k)
    seen=(a>0)&(mass>0)
    # Different self-supervised targets are separate development ablations.
    for name,target in zip(names,targets):
        if target=='marginal':
            change=c.tensor(prior)[groups(h,k)]
        else:
            delta={'residual':corr,'partial':co,'concordant':both,'pair':pair,'repeat':repeat}[target]
            change=c.tensor(delta)[ix]
        payload=torch.where(seen,change*32,0.).round().clamp(-128,127).to(torch.int8)
        assert not payload.diagonal().any() and not payload[0].any() and not payload[:,0].any()
        payload=payload.cpu().numpy()
        dst=B/name/tag
        dst.parent.mkdir(exist_ok=True,parents=True)
        with dst.with_suffix('.part').open('wb')as f:np.savez_compressed(f,bias17=payload,statistics=table)
        dst.with_suffix('.part').replace(dst.with_suffix('.npz'))
        out=dict(scene=sc,teacher=t,source=proof,weights=proof['src'][0]['weights'],target=target,shape=[K,K],units=32,bins=k,
             entries=int(seen.sum()),positive=int((payload>0).sum()),negative=int((payload<0).sum()),
             delta=c.sha(payload),statistics=c.sha(table),model=c.sha(dst.with_suffix('.npz').read_bytes()),
             elapsed=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        dst.with_suffix('.tmp').write_text(json.dumps(out,indent=1));dst.with_suffix('.tmp').replace(dst.with_suffix('.json'))
    print(tag,round(time.monotonic()-start,3),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('targets',nargs='+')
    p.add_argument('--scenes',nargs='+',choices=c.SCENES,default=c.SCENES)
    p.add_argument('--teachers',nargs='+',choices=c.FIELDS,default=c.FIELDS)
    args=p.parse_args()
    names,targets=zip(*(x.split('=') for x in args.targets))
    assert all(n.isalnum() and n.startswith('B') for n in names)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(2300*2**20/torch.cuda.get_device_properties(0).total_memory)
    with torch.no_grad():
        for sc in args.scenes:
            for t in args.teachers:fit(sc,t,names,targets)
