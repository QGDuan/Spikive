"""Two-way disjoint camera supervision with real single-source event trajectories.
Each loss channel is continuous, computed only from the other training camera group."""
from tri import *
from scipy.optimize import minimize
from collections import defaultdict
from datetime import datetime,timezone
def train_guard(event,args):
 if event!='open':return
 path=args[0]
 if not isinstance(path,str):return
 path=str(Path(path).absolute())
 if any(w in path for w in ('/spikive-v32/','/predictions/','/reference/','/masks/','/newobjects/','/revision/','/holdout/','/runtime/','/final/models/','/pilot/','/feedback/','/masked-main/','/masked-extra/','/judge/','/references/','/predictions/','/calibration/','/dev/','/policy/','/free/data/','/free/ablation/','/study/','/receiver/','/diagnosis/','/data10/','/gsn-v14/')):raise PermissionError(path)
def probe(c):
 m=init(c);m['context']=0.
 return {k:m.get(k,0.)for k in theta}
def forward(v,r):
 b,p,g,rho,w,h,u,tw,tb,span,surface,launch,local,temporal,neighbors,fl,fa=v
 j=w*r['syn']+tw*r['wrep'];a=h*r['src']
 val=(r['kernel']*t.sigmoid(j)).sum(1)*t.sigmoid(a)
 m=t.segment_reduce(val*rho.pow(r['age']),'sum',lengths=r['num'],unsafe=True)
 U=b+p*(r['x']-r['c'])+u*r['z']+tb*r['cross']+span*r['span']+surface*r['surface']+launch*r['launch']+g*m/(1+m)+neighbors*r['near']
 return U,j,a
@t.no_grad()
def traces(e,A0,B0,proposal,pass_id=0,n=32,limit=320):
 rng=np.random.default_rng(310407);pool=np.flatnonzero(cpu(A0.visible&B0.visible))
 selected=rng.choice(pool,n,replace=False)
 data=defaultdict(list);log=[];dst=cpu(e.g)
 for c,alt,idx in [(A0,B0,selected[::2]),(B0,A0,selected[1::2])]:
    w=c.weights(proposal)
    shared=cpu(c.visible&alt.visible)
    for ix,seed in enumerate(idx.tolist()):
        tier=(ix+int(c is B0))%3 if pass_id else 2
        if pass_id:
            turns,z=c.run(seed,proposal,w,dst)
            out=turns[tier]
        else:out,z=c.respond(seed,proposal,w,dst)
        seen=out['seen'].astype(bool)&shared;seen[seed]=False
        launch=dst[seed][seen[dst[seed]]];seen[launch]=False
        rest=np.flatnonzero(seen)
        others=rng.choice(rest,min(limit-len(launch),len(rest)),replace=False)
        chosen=np.r_[launch,others]
        if not len(chosen):continue
        pre,post,lag,count,fired,tick=prefix(e.n,dst,out,chosen,len(launch)+len(others)//2)
        ii=gpu(chosen);src=gpu(pre);target=gpu(post)
        y=alt.query(seed)
        vec=unit(e.x[e.g[src]]-e.x[src,None]);dirn=unit(e.x[target]-e.x[src])
        proj=(1+(vec*dirn[:,None,:]).sum(-1).clamp(-1.,1.))**3
        proj=proj/proj.sum(-1,keepdim=True).clamp_min(1.e-12)
        record=dict(tier=t.full((len(ii),),tier,device='cuda',dtype=t.long),near=z['near'][ii],near_y=y['near'][ii]/alt.sd,
            delay=prior_mean(out,z['debt'],t.ones_like(z['known']),tick),delay_y=prior_mean(out,y['debt'],y['known'],tick),
            debt=z['debt'][ii],debt_y=y['debt'][ii],observed=y['known'][ii],
            clock=gpu(tick),x=z['x'][ii],c=z['c'].expand(len(ii)),z=z['z'].expand(len(ii)),cross=z['cross'][ii],span=z['span'].expand(len(ii)),
            angles=z['angles'][None,:].expand(len(ii),-1),angles_y=(y['angles']/alt.sd)[None,:].expand(len(ii),-1),
            surface=c.surface[ii],src_surface=c.surface[seed].expand(len(ii)),src_local_y=(alt.surface[seed]/alt.sd).expand(len(ii)),launch=gpu((tick==1).astype('f4')),fired=gpu(fired),kernel=proj,num=gpu(count),age=gpu(lag),
            syn=c.link[src],wrep=c.shared[src],src=z['x'][src],syn_y=alt.link[src]/alt.sd,wrep_y=alt.shared[src],
            both=(c.link[src]>-2)&(alt.link[src]>-2),vis=alt.visible[src],src_y=y['x'][src]/alt.sd,
            y=(y['x'][ii]-y['alt'])/alt.sd,cs_y=y['cross'][ii],span_y=(y['span']/alt.sd).expand(len(ii)),
            local_y=alt.surface[ii]/alt.sd,
            rep_count=z['counts'][ii], n_alt=y['counts'][ii])
        for k,v in record.items():data[k].append(v)
        log.append(dict(tier=tier,seed=seed,group=int(c.sub),taken=len(ii),active=len(out['ids']),events=out['events']))
 r={}
 for k,val in data.items():
    x=t.cat(val);r[k]=x.double()if x.dtype==t.float32 or k=='age'else x
 assert (r['num'][r['launch']==1]==1).all()and r['num'].sum()==len(r['src'])
 rr=dict(r,surface=contrast(r['surface'],r['src_surface'],r['cross'],proposal.get('law','linear')))
 U=forward(gpu(np.array([proposal[k]for k in theta])),rr)[0]
 if pass_id:
    U-=(r['tier']<2)*(proposal['inhibit']*r['debt']+proposal['adapt']*r['delay'])
    U-=(r['tier']==0)*(proposal['fine_local']*r['debt']+proposal['fine_adapt']*r['delay'])
 mismatch=(U>=0)!=r['fired']
 if not pass_id:assert not mismatch.any() or U[mismatch].abs().max()<1.e-5
 r['phase']=pass_id;return r,dict(starts=log,proposal=proposal,seeds=len(log),rows=len(U),edges=len(r['age']),launch=int(r['launch'].sum()),
         mismatch=int(mismatch.sum()),repeated=int((r['rep_count']>1).sum()),paired=int(((r['rep_count']>1)&(r['n_alt']>1)).sum()))
def fit(r,mode,design):
 law=design['law']
 r=dict(r)
 j=LAWS.index(design['angle']);r['span']=r['angles'][:,j];r['span_y']=r['angles_y'][:,j]
 r['surface']=contrast(r['surface'],r['src_surface'],r['cross'],law)
 r['local_y']=contrast(r['local_y'],r['src_local_y'],r['cs_y'],law)
 # Each intervention removes the corresponding observable and target together.
 cw=mode not in ['NoW','NoCross','NoJoint','Base']
 cb=mode not in ['NoB','NoCross','NoJoint','Base']
 sh=mode not in ['NoSpan','NoJoint','Base']
 lc=mode not in ['NoSurface','Base','NoJoint']
 phase=mode not in ['NoLaunch','Base']
 wtarget=t.sigmoid(r['syn_y']+cw*r['wrep_y']);atarget=t.sigmoid(r['src_y'])
 valid=r['kernel']*r['both'];i=(valid*wtarget).sum(1)/valid.sum(1).clamp_min(1.e-10)*atarget*r['vis']
 M=t.segment_reduce(i,'sum',lengths=r['num'],unsafe=True)
 ref=.5
 if design.get('neutral')=='event':ref=(i/(1+i))[r['vis']].mean()
 if design.get('neutral')=='local':ref=t.segment_reduce(i/(1+i),'mean',lengths=r['num'],unsafe=True)
 target=r['y']+M/(1+M)-ref
 if cb:target+=r['cs_y']*design['pair']
 if sh:
    raw=r['span_y']
    if design.get('align')=='events':raw=raw-raw.mean()
    if design.get('align')=='one':raw=t.nn.functional.softplus(raw)-np.log(2.)
    if design.get('align')=='energy':raw=(raw.exp()-1.).clamp(max=1.)
    target+=(raw.relu()if design.get('broad')else raw)*design['scale']
 if lc:
    term=r['local_y']
    if design.get('balance'):
        credit=1.
        if sh and design.get('share'):
            # Normalize the local-inhibition rebate to unit mean over observed events.
            # Squared radius is response mass. Dimensionality is fixed, not fit per scene.
            breadth=r['span_y']
            unit={'radius':1.,'mass':2.}[design['share']]
            relative=t.sigmoid(unit*breadth)
            credit=relative/relative.mean()
        term=term-credit*term.mean()
    target+=term*design['edge']
 mix=design.get('neighbor',0.)
 target+=mix*r['near_y']
 cost=design['cost']
 cur=design.get('current',.5)
 change=cost*(cur*r['debt_y']+(1.-cur)*r['delay_y'])
 # Symmetric target separation is optional, not a learned segmentation target.
 target+=design.get('refund',0.)*change
 y=t.sigmoid(target);ym=t.sigmoid(target-change)
 yp=t.sigmoid(target-design['fine']*change)
 ok=r['observed']
 assert ok.any()
 def evaluate(p):
    U,w,a=forward(p,r)
    sig=t.nn.functional.softplus
    ce=(sig(U)-y*U).mean()
    middle=U-p[12]*r['debt']-p[13]*r['delay']
    small=middle-p[15]*r['debt']-p[16]*r['delay']
    if r['phase']:
        l2=(r['tier']==2)&ok;l1=(r['tier']==1)&ok;l0=(r['tier']==0)&ok
        ce=((sig(U)-y*U)*l2).sum()/l2.sum()
        mid_ce=((sig(middle)-ym*middle)*l1).sum()/l1.sum()
        fine_ce=((sig(small)-yp*small)*l0).sum()/l0.sum()
    else:
        mid_ce=((sig(middle)-ym*middle)*ok).sum()/ok.sum()
        fine_ce=((sig(small)-yp*small)*ok).sum()/ok.sum()
    ce=(ce+mid_ce+fine_ce)/3.
    wr=((sig(w)-wtarget*w)*r['both']).sum()/r['both'].sum()
    hr=((sig(a)-atarget*a)*r['vis']).sum()/r['vis'].sum()
    loss=ce+wr+hr+.5*p.square().sum()/len(y)
    grad=t.autograd.grad(loss,p)[0]
    return t.cat([loss.detach().reshape(1),grad])
 params=np.array([-.5,3.,1.,.8,3.,3.,3.]+[0.]*10)
 bounds=[(None,None),(0,None),(0,None),(.0001,.9999),(0,None),(0,None),(0,None)]
 bounds+=[(0,None)if use else(0,0)for use in [cw,cb,sh,lc]]+[(None,None)if phase else(0.,0.)]
 bounds+=[(0,None)if active else (0,0)for active in [cost and mode!='NoLocal',cost and mode!='NoTime',design.get('smooth',False)]]
 bounds+=bounds[12:14]
 args=t.tensor(params,dtype=t.float64,device='cuda',requires_grad=True)
 stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
 with t.cuda.stream(stream):
    evaluate(args);evaluate(args)
 t.cuda.current_stream().wait_stream(stream)
 graph=t.cuda.CUDAGraph()
 with t.cuda.graph(graph,stream=stream):response=evaluate(args)
 def obj(v):
    with t.no_grad():args.copy_(t.from_numpy(v))
    graph.replay();x=cpu(response)
    return float(x[0]),x[1:]
 g=obj(params)[1];check=cpu(evaluate(args))
 assert np.allclose(g,check[1:],atol=1e-12)
 err=max(abs((obj(params+dh)[0]-obj(params-dh)[0])/2.e-5-grad) for dh,grad in zip(np.eye(len(theta))*1.e-5,g))
 assert err<1.e-6
 a=minimize(obj,params,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=180,maxls=50,gtol=1.e-8,ftol=1.e-10))
 assert a.success,a
 x=gpu(a.x);u=forward(x,r)[0]
 return dict(parameters=dict(zip(theta,a.x)),loss=float(a.fun),steps=int(a.nit),grad_error=err,target=float(y.mean()),active=float((u>=0).double().mean()),
             bias=float((t.sigmoid(u)-y).mean()),dW=float(a.jac[7]),dB=float(a.jac[8]),dD=float(a.jac[10]))
variations={'Full':dict(pair=1.,scale=1.,edge=1.),'Repeat':dict(pair=1.,scale=1.,edge=0.),'Shape':dict(pair=0.,scale=1.,edge=0.),'Edge':dict(pair=0.,scale=0.,edge=1.)}
def train(s,tag,controls):
 dest=T/f'{tag}/models/{s}.json'
 if dest.exists():return
 t.cuda.reset_peak_memory_stats();start=now()
 with t.no_grad():
    e=scene(s);R=apertures(e);a=Triple(e,R,A);b=Triple(e,R,H)
    r,log=traces(e,a,b,probe(a))
 models={};info={}
 for name,(mode,config)in controls.items():
    tic=now()
    rec=fit(r,mode,config);rec.update(ms=now()-tic,design=config,mode=mode)
    models[name]=dict(rec.pop('parameters'),law=config['law'],angle=config['angle']);info[name]=rec
 if any(v[1].get('refit') for v in controls.values()):
    oldinfo=dict(info);initial=dict(models)
    for name,(mode,config)in controls.items():
        if not config.get('refit'):continue
        with t.no_grad():batch,check=traces(e,a,b,initial[name],pass_id=1)
        qr=fit(batch,mode,config)
        models[name]=dict(qr.pop('parameters'),law=config['law'],angle=config['angle'])
        info[name]=dict(qr,design=config,mode=mode,initial=initial[name],first=oldinfo[name],again=check)
        del batch
 assert not e.token.requires_grad and sha(cpu(e.token))==e.lock['token']
 mem=t.cuda.max_memory_reserved()//2**20
 cfg=dict(scene=s,models=models,trace=log,fit=info,source=e.lock,ms=now()-start,MiB=mem)
 save(dest,cfg)
 print(s,log['rows'],log['mismatch'],np.round(list(next(iter(models.values())).values())[:-2],3),round(cfg['ms']),mem,flush=True)
if __name__=='__main__':
 sys.addaudithook(train_guard);setup()
 stage=sys.argv[1]
 controls=read(T/f'{stage}/config.json')
 for s in sys.argv[2:]or all_scenes:
    train(s,stage,controls);t.cuda.empty_cache()

