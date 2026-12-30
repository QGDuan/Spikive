"""Alternative independent observation of a contact through physically adjacent addresses."""
from fit_bias import *
def links(sc,z,proof):
    f=c.R/f'stage/{sc}.adj'
    a=np.fromfile(f,'<u4')
    assert c.sha(a)==proof['src'][0]['adj'] and a.size==len(z)*12
    rows=z.astype('i4')[:,None]*K+z[a.reshape(-1,12)]
    x=c.tensor(np.bincount(rows.ravel(),minlength=K*K).reshape(K,K))
    x=x+x.T
    x[0]=0;x[:,0]=0;x.fill_diagonal_(0)
    return x/x.sum(1,keepdim=True).clamp_min(1)
def fit_space(sc,t,names,targets):
    tic=time.monotonic()
    tag=c.job(sc,t)
    z,m,u,v,w,proof=own(sc,t)
    n=len(u)
    k=16
    table=np.zeros((4,k*k),dtype=np.float64)
    m0=m/(m.sum()/(m>0).sum())
    mass=m0[:,None]*m0/n
    mass.fill_diagonal_(0)
    T=links(sc,z,proof)
    # A prediction from the target's other neighbors. A direct edge never
    # votes on itself, and the pair is also masked in the profile similarity.
    def neighborhood(a):
        return a@T.T
    for r in range(n):
        a=((u.sum(0)-u[r])/(n-1)).clamp(0,1)
        h=similarity(a,m)
        g=neighborhood(a)
        keep=(a>0)&(mass>0)
        flat=keep.flatten().nonzero(as_tuple=True)[0]
        def take(x):return x.view(-1)[flat]
        ix=(groups(take(h),k)*k+groups(take(g),k)).cpu().numpy()
        weight=take(mass)
        y=take(u[r]).clamp(0,1)
        v2=take(v[r]).clamp(0,1)
        for i,x in enumerate((y,1-y,v2,(1-2*y+v2).clamp_min(0))):
            table[i]+=np.bincount(ix,(x*weight).cpu().numpy(),minlength=k*k)
    a=u.mean(0);vv=v.mean(0)
    h=similarity(a,m)
    g=neighborhood(a)
    index=groups(h,k)*k+groups(g,k)
    seen=(a>0)&(mass>0)&(T.sum(1)[None,:]>0)
    y,b,v2,w2=table
    prior=odds(y.sum(),b.sum())
    def row(x):return np.repeat(x.reshape(k,k).sum(1),k)
    def col(x):return np.tile(x.reshape(k,k).sum(0),k)
    ll=c.tensor(odds(y,b))[index]
    L=ll-c.tensor(odds(row(y),row(b)))[index]
    H=ll-c.tensor(odds(col(y),col(b)))[index]
    marginal=ll-prior
    area=vv@m
    scale=c.rank(area,m)[:,None]
    _,x=c.ply(c.V14(sc,t))
    f=torch.nn.functional.normalize(c.tensor(x[:,61:93].copy()))
    center=c.tensor(c.incidence(z).T@f.cpu().numpy())/m[:,None].clamp_min(1)
    center[0]=0
    peer=((a*m)@center)/(a@m)[:,None].clamp_min(1e-8)
    d=c.rank(1-(peer*center).sum(1),m)[:,None]
    assert c.sha(d.cpu().numpy())==proof['het']
    amb=(1.-area/(a@m).clamp_min(1e-8)).clamp(0,1)[:,None]
    local=((vv-a.square())/(a*(1-a)).clamp_min(1e-8)).clamp(0,1)
    risk=d*(1-scale)
    def sharpen(x):return x.square()/(x.square()+(1-x).square())
    def voltage(e):
        return 1.5*proof['src'][0]['weights'][1]*(sharpen(a+e*(ll.sigmoid()-a))-sharpen(a))
    for name,target in zip(names,targets):
        if target=='spatial':change=L
        elif target=='support':change=H
        elif target=='narrow':change=risk*marginal
        elif target=='joint':change=(L+H)*.5
        elif target=='control':change=amb*L
        elif target=='correct':change=voltage(d*amb)
        elif target=='local':change=voltage(local)
        elif target=='risk':change=voltage(risk)
        else:raise KeyError(target)
        payload=torch.where(seen,change*32,0.).round().clamp(-128,127).to(torch.int8)
        assert not payload.diagonal().any() and not payload[0].any() and not payload[:,0].any()
        payload=payload.cpu().numpy()
        dst=B/name/tag;dst.parent.mkdir(exist_ok=True,parents=True)
        with dst.with_suffix('.part').open('wb')as f:np.savez_compressed(f,bias17=payload,statistics=table)
        dst.with_suffix('.part').replace(dst.with_suffix('.npz'))
        out=dict(scene=sc,teacher=t,source=proof,weights=proof['src'][0]['weights'],target=target,shape=[K,K],units=32,bins=k,
             entries=int(seen.sum()),positive=int((payload>0).sum()),negative=int((payload<0).sum()),
             delta=c.sha(payload),statistics=c.sha(table),model=c.sha(dst.with_suffix('.npz').read_bytes()),
             elapsed=time.monotonic()-tic,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        dst.with_suffix('.tmp').write_text(json.dumps(out,indent=1));dst.with_suffix('.tmp').replace(dst.with_suffix('.json'))
    print(tag,round(time.monotonic()-tic,3),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('targets',nargs='+')
    p.add_argument('--scenes',nargs='+',choices=c.SCENES,default=c.SCENES)
    p.add_argument('--teachers',nargs='+',choices=c.FIELDS,default=c.FIELDS)
    args=p.parse_args()
    names,targets=zip(*(x.split('=')for x in args.targets))
    assert all(n.isalnum() and n.startswith('B') for n in names)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(2300*2**20/torch.cuda.get_device_properties(0).total_memory)
    with torch.no_grad():
        for sc in args.scenes:
            for t in args.teachers:fit_space(sc,t,names,targets)
