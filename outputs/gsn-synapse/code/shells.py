"""Distil frozen multiview targets into an outgoing real-SH field per GS.
Scene-independent sampling. The fitter has no test queries, masks or labels."""
from harmonic import *
from grow import index,Context
import time,sys
PEDGES=(.35,.7,1.,1.5)
def teacher(tables,S,J):
    total=torch.zeros((len(S),len(J)),device=S.device,dtype=torch.int32)
    positive=torch.zeros_like(total)
    for rows,q,c,receivers,member in tables:
        w=torch.minimum(c[S,None],receivers[None])*q[S,None]
        positive+=w*torch.index_select(member,0,rows[S])
        total+=w
    return ((positive>=13770)&(100*positive>=53*total))&(S[:,None]!=J[None,:])
def radius(d,y):
    n=y.sum(1)
    order=d.masked_fill(~y,torch.inf).sort(dim=1).values
    r=order.gather(1,((n*9+9)//10-1).clamp_min(0)[:,None])
    return torch.where((n>=3)[:,None],r,0.).clamp_min(1e-8)
def solve(design,flag,membership,L):
    m=(L+1)**2
    x=design[:,:,:m]
    a=x.transpose(1,2)*flag[:,None,:]
    count=flag.sum(1).float()
    penalty=torch.arange(m,device=x.device).float().sqrt().floor()
    lam=(penalty*(penalty+1))[None,:]*count[:,None]*.00025+.0005
    coef=torch.linalg.solve_ex(a@x+torch.diag_embed(lam),a@membership.float()[:,:,None])[0].flatten(1)
    return coef
def fit(x,S,J,tables,control=True):
    valid=teacher(tables,S,J)
    vec=x[J][None]-x[S][:,None]
    d=vec.norm(dim=-1)
    Y=sh(unit(vec),2)
    r=radius(d,valid)
    stats={'r':r,'p':valid.sum(1,keepdim=True)}
    if control:
        stats['angle']=solve(Y,d>1e-8,valid,2)
    ratio=d/r
    masks=[((ratio>l)&(ratio<=h)) for l,h in zip((0.,)+PEDGES,PEDGES)]
    for L in ([0,1,2] if control else [2]):
        stats['L'+str(L)]=torch.stack([solve(Y,f,valid,L) for f in masks],dim=1)
    return stats
def train(k,count=8192,bs=512,control=True):
    C=Context(k)
    x=torch.as_tensor(np.load(OLD/'models'/f'{k}.npz')['xyz'],device='cuda')
    j=np.sort(np.random.default_rng(97).choice(C.n,min(C.n,count),replace=False))
    tables=list(index(C,j));J=torch.as_tensor(j,device=x.device)
    S=torch.arange(C.n,device=x.device)
    accum=[]
    start=time.time()
    for i,s in enumerate(S.split(bs)):
        out=fit(x,s,J,tables,control)
        accum.append({k:v.cpu().numpy() for k,v in out.items()})
        if i==15:print(k,'estimated seconds',round((time.time()-start)*C.n/(bs*16),1),flush=True)
    raw={k:np.concatenate([z[k] for z in accum]) for k in accum[0]}
    post={n:a.astype('<f2') if n not in ('p','r') else a.astype('<u2' if n=='p' else '<f4') for n,a in raw.items()}
    assert all(np.isfinite(a).all() for a in post.values())
    np.savez(ROOT/'models'/f'{k}_sweep.npz',**post)
    np.savez(ROOT/'models'/f'{k}_sh.npz',r=post['r'],L2=post['L2'])
    print(k,'finished',C.n,'sufficient support',float((post['p']>=3).mean()),'seconds',round(time.time()-start,2),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:train(name)
