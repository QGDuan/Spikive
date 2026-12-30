"""On-policy arrival replay. Only frozen response amplitudes in held cameras supervise the fit."""
from core31 import *
import os
from scipy.optimize import minimize
from collections import defaultdict
def init(ctx):
    p=float(ctx.sd.reciprocal())
    return dict(zip(KEYS,[-.5,p,1.,.8,p,p,p]))
def prefix(n,dst,out,chosen,early=0):
    # Presynaptic event IDs up to the actual decision tick, untruncated.
    fire=out['ids'];ticks=out['ticks']
    term=np.full(n,np.iinfo('i4').max,np.int32)
    term[fire]=ticks
    loc=np.full(n,-1,np.int32);loc[chosen]=np.arange(len(chosen))
    d=loc[dst[fire]].ravel()
    arc=np.flatnonzero(d>=0)
    j=d[arc]
    time=ticks[arc//16]+1
    use=time<=term[chosen[j]]
    j,arc,time=j[use],arc[use],time[use]
    last=np.zeros(len(chosen),np.int32);np.maximum.at(last,j,time)
    assert (last>0).all()
    fired=term[chosen]!=np.iinfo('i4').max
    assert np.array_equal(last[fired],term[chosen[fired]])
    # Reception at the earliest arrival is a true prefix even for cells firing later.
    if early:
        first=np.full(len(chosen),np.iinfo('i4').max,np.int32)
        np.minimum.at(first,j,time)
        last[:early]=first[:early]
        valid=time<=last[j]
        j,arc,time=j[valid],arc[valid],time[valid]
        fired=term[chosen]==last
    order=np.argsort(j,kind='stable')
    return fire[arc[order]//16],chosen[j[order]],(last[j]-time)[order],np.bincount(j,minlength=len(chosen)),fired,last
def gather(ctx,other,dst,qs,m,rng,limit,early=False):
    e=ctx.e;weights=field(e,ctx.link,m['edge'])
    shared=cpu(ctx.visible&other.visible)
    collected=defaultdict(list);info=[]
    for ix,seed in enumerate(qs):
        seed=int(seed)
        out,(a,c,z)=ctx.activate(seed,m,'V31',weights,dst)
        seen=out['seen'].astype(bool)&shared;seen[seed]=False
        selected=np.flatnonzero(seen)
        if len(selected)==0:continue
        if early=="launch":
            # Explicitly include the sparse first wave. Never infer it from final membership.
            launch=dst[seed][seen[dst[seed]]]
            seen[launch]=False
            rest=np.flatnonzero(seen)
            others=rng.choice(rest,min(limit-len(launch),len(rest)),replace=False)
            selected=np.r_[launch,others]
            first=len(launch)+len(others)//2
        else:
            if len(selected)>limit:selected=rng.choice(selected,limit,replace=False)
            first=len(selected)//2 if early else 0
        presyn,receiver,lag,count,fired,tick=prefix(e.n,dst,out,selected,first)
        b,d,v=other.inputs(seed)
        post=gpu(selected);src=gpu(presyn);target=gpu(receiver)
        vec=unit(e.x[e.g[src]]-e.x[src,None])
        direction=unit(e.x[target]-e.x[src])
        ker=(1+(vec*direction[:,None,:]).sum(-1).clamp(-1.,1.))**3
        ker=ker/ker.sum(-1,keepdim=True).clamp_min(1.e-12)
        # Replay identities are an independent check of the online-to-training bridge.
        payload=dict(tick=gpu(tick),x=a[post],c=c.expand(len(post)),z=z.expand(len(post)),y=(b[post]-d)/other.sd,yz=(v/other.sd).expand(len(post)),
                     count=gpu(count),lag=gpu(lag),emission=a[src],row=ker,contacts=ctx.link[src],fired=gpu(fired),
                     exposure=b[src]/other.sd,match=other.link[src]/other.sd,valid=other.visible[src],
                     reliability=(ctx.link[src]>-2)&(other.link[src]>-2))
        for key,val in payload.items():collected[key].append(val)
        info.append(dict(seed=seed,rows=len(post),edges=len(src),fired=len(out['ids']),events=out['events'],sub=ctx.sub))
    return {k:t.cat(v)for k,v in collected.items()},info
def train_rows(e,R,m,which,seeds=32,limit=512,policy="Local",early=False):
    rng=np.random.default_rng(310407+which)
    pre=Context(e,R,A,policy);alt=Context(e,R,H,policy)
    visible=cpu(pre.visible&alt.visible)
    qs=rng.choice(np.flatnonzero(visible),size=seeds,replace=False)
    dst=cpu(e.g)
    if m is None:m=init(pre)
    u,uinfo=gather(pre,alt,dst,qs[::2],m,rng,limit,early)
    v,vinfo=gather(alt,pre,dst,qs[1::2],m,rng,limit,early)
    rows={}
    for k in u:
        x=t.cat([u[k],v[k]])
        rows[k]=x.double()if x.dtype==t.float32 else x
    rows['count']=rows['count'].long()
    rows['lag']=rows['lag'].double()
    return rows,uinfo+vinfo,m
def integrate(w,h,rho,r):
    syn=(r['row']*t.sigmoid(w*r['contacts'])).sum(1)
    i=syn*t.sigmoid(h*r['emission'])*rho.pow(r['lag'])
    return t.segment_reduce(i,'sum',lengths=r['count'],unsafe=True)
def logit(v,r):
    m=dict(zip(KEYS,v))
    B=current(r['x'],r['c'],r['z'],m)
    M=integrate(m['edge'],m['emit'],m['rho'],r)
    return B+m['G']*M/(1.+M)
def teach(r):
    # Contact amplitudes from the complementary train cameras, without a mask predictor.
    release=t.sigmoid(r['exposure'])
    syn=t.sigmoid(r['match'])
    good=r['reliability']
    ker=r['row']*good
    evidence=(ker*syn).sum(1)/ker.sum(1).clamp_min(1.e-10)
    m=t.segment_reduce(evidence*release*r['valid'],'sum',lengths=r['count'])
    return dict(release=release,syn=syn,good=good,latent=m/(1.+m))
def fit(rows,mode):
    r=rows
    teacher=teach(r)
    target=r['y']+r['yz']
    if mode=='Charge':target=target+teacher['latent']-.5
    if mode in ("Compress","NoLaunch","NoGain","NoScale","Balanced"):target=target+teacher['latent']-2./3.
    if mode=="NoScale":target=target-r['yz']
    weight=t.ones_like(target)
    if mode=="NoLaunch":
        weight[r['tick']==1]=0.
        weight/=weight.mean()
    if mode=="Balanced":
        weight=t.where(r['tick']==1,.5/(r['tick']==1).double().mean(),.5/(r['tick']>1).double().mean())
    if mode=='Retain':target=target+.5*(teacher['latent']-.5)
    if mode=='Linear':target=r['y']
    if mode=='Mean':target=r['y']+.5*r['yz']
    y=t.sigmoid(target)
    sy=teacher['syn'];ay=teacher['release']
    assert int(r['count'].sum())==len(r['lag']) and int(r['count'].min())>0
    def evaluate(p):
        u=logit(p,r)
        sig=t.nn.functional.softplus
        ce=((sig(u)-y*u)*weight).mean()
        w=p[4]*r['contacts'];h=p[5]*r['emission']
        wr=((sig(w)-sy*w)*teacher['good']).sum()/teacher['good'].sum()
        hr=((sig(h)-ay*h)*r['valid']).sum()/r['valid'].sum()
        loss=ce+wr+hr+.5*p.square().sum()/len(y)
        grad=t.autograd.grad(loss,p)[0]
        return t.cat([loss.detach().reshape(1),grad])
    def direct(v):
        p=t.tensor(v,dtype=t.float64,device='cuda',requires_grad=True)
        x=cpu(evaluate(p))
        return float(x[0]),x[1:]
    obj=direct
    params=np.array([-.5,3.,1.,.8,3.,3.,3.])
    bounds=[(None,None),(0,None),(0,None),(.0001,.9999),(0,None),(0,None),(0,None)]
    if mode=="NoGain":bounds[2]=(0.,0.)
    if mode=="NoScale":bounds[6]=(0.,0.)
    if os.environ.get('V31_GRAPH')=='1':
        # Fixed shape and parameters on device. Capture only the differentiable
        # local replay. The discrete event trace and optimizer are unchanged.
        args=t.tensor(params,dtype=t.float64,device='cuda',requires_grad=True)
        stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            evaluate(args);evaluate(args)
        t.cuda.current_stream().wait_stream(stream)
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=stream):
            response=evaluate(args)
        def captured(v):
            with t.no_grad():args.copy_(t.from_numpy(v))
            graph.replay()
            x=cpu(response)
            return float(x[0]),x[1:]
        a,b=direct(params)
        q,h=captured(params)
        assert a==q and np.array_equal(b,h)
        obj=captured
    g=obj(params)[1]
    err=max(abs((obj(params+dh)[0]-obj(params-dh)[0])/2.e-5-grad)for dh,grad in zip(np.eye(7)*1.e-5,g))
    assert err<1.e-6
    a=minimize(obj,params,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=160,maxls=50,gtol=1.e-8,ftol=1.e-10))
    assert a.success,a
    x=gpu(a.x);u=logit(x,r)
    return dict(parameters=dict(zip(KEYS,a.x)),loss=float(a.fun),steps=int(a.nit),grad_error=err,rows=len(y),
                edges=len(r['emission']),mean_target=float(y.mean()),pred_positive=float((u>=0).double().mean()))
def train(s,dest,modes=('Core','Charge','Mean','Linear')):
    start=time.perf_counter()
    with t.no_grad():
        e=scene(s);R=spectrum(e)
        r,details,m=train_rows(e,R,None,0)
        score=logit(gpu(np.array([m[k]for k in KEYS])),r)
        mismatch=(score>=0)!=r['fired']
        assert not mismatch.any() or score[mismatch].abs().max()<1.e-5
    fits={}
    for name in modes:
        f=fit(r,name);fits[name]=f
        print(s,name,np.round(list(f['parameters'].values()),4),f['rows'],round(f['pred_positive'],3),flush=True)
    assert sha(cpu(e.token))==e.lock['token']
    save(dest/f'{s}.json',dict(scene=s,source=e.lock,models=fits,default=modes[0],probe=m,details=details,probe_mismatch=int(mismatch.sum()),
        seconds=time.perf_counter()-start,MiB=t.cuda.max_memory_reserved()//2**20))
if __name__=='__main__':
    setup()
    for s in (sys.argv[1:]or SCENES):
        train(s,U/'work/trial');t.cuda.empty_cache()
