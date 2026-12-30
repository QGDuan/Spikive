"""Jointly estimate W, B, G, retention on paired frozen encoder exposures.
Only training views 0,2,...,14 provide the contacts. Odd views give the target ordering.
A synapse belongs to its sender, so inbound samples are drawn from the transposed graph.
"""
from persistence import spectrum,samples,reg
from io30 import *
from scipy.optimize import minimize
KEYS=['b','pair','G','rho','edge','emit','context']
def noise(e,sub=ALL):
    idx=t.arange(e.n,device='cuda',dtype=t.int32)
    a=e.sim(idx,random_pair(e),sub);a=a[a>-2]
    return a.mean(),a.std()
def scale(E,mean,std):
    # Middle octaves 2,4,8,16 of a 64-token image. Neither the self cell nor antipodal corners dominate.
    return ((E-mean)/std.clamp_min(1.e-6))[:,1:5].mean(1)
def pop(e,R,sub,j):
    T=R.reshape(15,4096,8)
    ref=T[[k for k in range(15)if (sub>>k)&1]].reshape(-1,8)
    mu,sd=ref.mean(0),ref.std(0)
    z=scale(samples(e,R,j,sub),mu,sd)
    return z
def inverse(e):
    # Stable subsampling of actual incoming edges, without using target features.
    rng=np.random.default_rng(301806)
    ids=cpu(e.g)
    q=cpu(e.q)
    position=np.full(e.n,-1,'i4');position[q]=np.arange(len(q))
    group=position[ids.ravel()]
    order=np.flatnonzero(group>=0).astype('i4')
    rng.shuffle(order);order=order[np.argsort(group[order],kind='stable')]
    counts=np.bincount(group[order],minlength=len(q))
    left=counts.cumsum()-counts
    slots=left[:,None]+np.arange(16)
    valid=slots<(left+counts)[:,None]
    slots=np.where(valid,slots,0)
    arcs=order[slots]
    return gpu(arcs//16),gpu(valid)
def sender_rows(e,q,ii,contacts):
    # Angular kernel against each sender's 16-way outgoing fan.
    out=[];other=[]
    for ix in t.arange(len(q),device='cuda').split(4096):
        i=ii[ix];v=unit(e.x[e.g[i]]-e.x[i,None])
        d=unit(e.x[q[ix]][:,None,:]-e.x[i])
        p=(1.+(v*d[:,:,None,:]).sum(-1).clamp(-1.,1.))**3
        out.append(p/p.sum(-1,keepdim=True).clamp_min(1.e-12));other.append(contacts[i])
    return t.cat(out),t.cat(other)
def trials30(e,R=None):
    q=e.q;a,c=e.ac.T
    y=e.sim(q,e.ac,H);x=e.sim(q,e.ac,A)
    seen=(x.min(1).values>-2)&(y.min(1).values>-2)&(y[:,0]!=y[:,1])
    R=spectrum(e)if R is None else R
    vals=[]
    for sub in (A,H):
        scalevec=pop(e,R,sub,e.ac.flatten()).reshape(-1,2)
        mu,sd=noise(e,sub)
        vals.append(sd*(scalevec[:,0]-scalevec[:,1]))
    ii,real=inverse(e)
    ia=e.sim(a,ii,A);ic=e.sim(c,ii,A)
    rel=((e.x[ii]-e.x[a,None]).square().sum(-1)<(e.x[q]-e.x[a]).square().sum(-1)[:,None]) & (ia>ic) & real
    gen=t.Generator(device='cuda').manual_seed(301201)
    lag=t.randint(0,7,ia.shape,generator=gen,device='cuda')
    rel&=t.rand(ia.shape,generator=gen,device='cuda')<.75
    ok=rel.any(1)&seen
    lag[~rel]=8;lag-=lag.min(1).values[:,None]
    j=t.arange(len(q),device='cuda')
    index=t.arange(e.n,device='cuda',dtype=t.int32)
    P,W=sender_rows(e,q[ok],ii[ok],e.sim(index,e.g,A))
    return [z[ok].double()for z in [x[:,0]-x[:,1],y[:,0]-y[:,1],*vals,ia,lag,rel,j%5]]+[P.double(),W.double()]
def fit30(data,mode):
    tr,va=[tuple(v[idx].contiguous() for v in data)for idx in (data[7]!=0,data[7]==0)]
    def target(rows):
        gap=rows[1]
        if mode in ('Joint','Tied','Half','ScaleOnly'):
            gap=gap+rows[3]*(.5 if mode=='Half' else 1.)
        return (gap>0).double()
    def terms(v,rows):
        b,p,G,rho,w,h,u=v
        dx,dy,ex,ey,ia,lag,ok,j,P,W=rows
        a=t.sigmoid(h*ia)
        k=(t.sigmoid(w*W)*P).sum(-1)
        m=(ok*k*a*rho.pow(lag)).sum(-1)
        bias=b+p*dx+u*ex
        if mode in ('Tied','ScaleOnly'):bias=b+p*(dx+ex)
        return bias+G*m/(1.+m)
    y=target(tr);wt=t.where(y>0,.5/y.mean(),.5/(1-y.mean()))
    def loss(x):
        v=t.tensor(x,dtype=t.float64,device='cuda',requires_grad=True)
        score=terms(v,tr)
        err=(wt*(t.nn.functional.softplus(score)-y*score)).mean()
        rank=tr[0]*tr[1].sign()
        err=err+sum(t.nn.functional.softplus(-v[k]*rank).mean()for k in (4,5))
        err=err+.5*v[[1,2,4,5,6]].square().sum()/len(y)
        err.backward()
        return float(err.detach()),cpu(v.grad)
    init=np.array([-1.,2.,1.,.8,2.,2.,1.])
    bds=[(None,None),(0,None),(0,None),(.0001,.9999),(0,None),(0,None),(0,None)]
    if mode in ('NoScale','Tied','ScaleOnly'):bds[6]=(0,0)
    if mode=='ScaleOnly':bds[2]=(0,0)
    grad=loss(init)[1]
    err=max(abs((loss(init+h)[0]-loss(init-h)[0])/(2e-5)-g)for h,g in zip(np.eye(len(init))*1e-5,grad))
    assert err<1e-6
    opt=minimize(loss,init,jac=True,bounds=bds,method='L-BFGS-B',options=dict(maxiter=240,gtol=1e-8,ftol=1.e-11,maxls=50))
    assert opt.success,opt
    v=gpu(opt.x)
    if mode in ('Tied','ScaleOnly'):opt.x[-1]=opt.x[1]
    return dict(parameters=dict(zip(KEYS,opt.x)),objective=mode,loss=float(opt.fun),gradient_error=err,train=len(y),held=len(va[0]),accuracy=float(((terms(v,va)>=0)==target(va)).double().mean()),steps=int(opt.nit))
def train(s,modes):
    p=U/'data'/f'{s}.json'
    tic=time.monotonic()
    e=scene(s);d=trials30(e)
    models={}
    for mode in modes:
        m=fit30(d,mode)
        models[mode]=m
        print(s,mode,np.round(list(m['parameters'].values()),4),round(m['accuracy'],3),flush=True)
    save(p,dict(scene=s,source=e.lock,models=models,seconds=time.monotonic()-tic,MiB=t.cuda.max_memory_reserved()//2**20))
if __name__=='__main__':
    gpu_setup()
    for s in (SCENES if len(sys.argv)==1 else sys.argv[1:]):
        train(s,['Joint','Tied','NoScale','ScaleOnly']);t.cuda.empty_cache()
