"""A model-local homeostatic threshold from repeated contact probabilities."""
from fit_bias import *
def fit_home(sc,t,names,targets):
    start=time.monotonic()
    tag=c.job(sc,t)
    z,m,u,v,w,proof=own(sc,t)
    n=len(u)
    a=u.mean(0);vv=v.mean(0)
    area=vv@m
    h=similarity(a,m)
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
    seen=(a>0)&(m[:,None]*m>0)
    seen.fill_diagonal_(False)
    def logodds(p,n):
        return (.5+p).log()-(.5+(n-p).clamp_min(0)).log()
    def rates(x):
        N=m.sum()-m
        pos=m@x-x.diagonal()*m
        y=x@m-x.diagonal()*m
        N0=N@m
        central=logodds(pos@m,N0)
        sender=logodds(y,N)
        receiver=logodds(pos,N)
        return torch.stack([sender,receiver,central.expand_as(pos)])
    table=torch.stack([rates(x)for x in u]).cpu().numpy()
    # Shared source/receiver rates are both fit using equal total physical mass
    # per family, holding out the address's self-response from both directions.
    sender,receiver,center=rates(a)
    home=(center-receiver)[None,:]
    relative=sender[:,None]-receiver[None,:]
    refine=sender[:,None]-center[:,None]
    def sharpen(x):return x.square()/(x.square()+(1-x).square())
    prior=proof['src'][0]['weights'][1]
    interior=sharpen(a)
    material=vv/(1-2*a+2*vv).clamp_min(1e-6)
    ensemble=sharpen(u).mean(0)
    def stochastic(b):
        # The click cosine cancels for a deterministic linear response.
        # Here we integrate the contact-only ceiling for one exposed unit.
        val=(sharpen(u)-.5)*(1.5*prior)+b
        closed=(interior-.5)*(1.5*prior)+b
        return torch.logit(val.sigmoid().mean(0),eps=1e-7)-closed
    bias,_,_,gain,_=proof['src'][0]['weights']
    for name,target in zip(names,targets):
        if target=='marginal':change=1.5*prior*(ensemble-interior)
        elif target=='agreement':change=1.5*prior*(material-interior)
        elif target=='ceiling':change=stochastic(bias+gain)
        elif target=='one':change=stochastic(bias+gain*.5)
        elif target=='initial':change=stochastic(bias)
        elif target=='shrink':change=amb*(amb*home+(1-amb)*relative)
        elif target=='adaptive':change=amb*(d*home+(1-d)*relative)
        elif target=='model':change=amb*home+(1-amb)*relative
        elif target=='mix':change=d*home+(1-d)*relative
        elif target=='hedge':change=amb*home+(1-d)*relative
        elif target=='home':change=home
        elif target=='balance':change=relative
        elif target=='hetero':change=d*home
        elif target=='uncertainty':change=amb*home
        elif target=='common':change=h*home
        elif target=='plastic':change=local*home
        elif target=='scope':change=-refine
        elif target=='extent':change=refine
        elif target=='rescue':change=risk*home
        elif target=='context':change=amb*relative
        else:raise KeyError(target)
        payload=torch.where(seen,change*32,0.).round().clamp(-128,127).to(torch.int8)
        assert not payload.diagonal().any() and not payload[0].any() and not payload[:,0].any()
        payload=payload.cpu().numpy()
        dst=B/name/tag;dst.parent.mkdir(exist_ok=True,parents=True)
        with dst.with_suffix('.part').open('wb')as f:np.savez_compressed(f,bias17=payload,statistics=table)
        dst.with_suffix('.part').replace(dst.with_suffix('.npz'))
        out=dict(scene=sc,teacher=t,source=proof,weights=proof['src'][0]['weights'],target=target,shape=[K,K],units=32,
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
    names,targets=zip(*(x.split('=')for x in args.targets))
    assert all(n.isalnum() and n.startswith('B') for n in names)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(2300*2**20/torch.cuda.get_device_properties(0).total_memory)
    with torch.no_grad():
        for sc in args.scenes:
            for t in args.teachers:fit_home(sc,t,names,targets)
