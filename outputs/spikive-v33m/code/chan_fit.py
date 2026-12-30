"""Matched copy of V33 fit with an observable-only Mask term in the same potential gradient."""
from train import *
def fit_mask(r,mode,design,truth,valid_mask,contact=None):
 def voltage(v,rows):
    z,w,a=forward(v[:len(theta)],rows)
    return z+rows['channel']@v[len(theta):],w,a
 width=r['channel'].shape[1]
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
 def mask_ce(p):
    U=voltage(p,r)[0]
    middle=U-p[12]*r['debt']-p[13]*r['delay']
    small=middle-p[15]*r['debt']-p[16]*r['delay']
    potentials=t.stack((small,middle,U),1)
    losses=t.nn.functional.softplus(potentials)-truth*potentials
    return (losses.mean(1)*valid_mask).sum()/valid_mask.sum().clamp_min(1)
 def contact_ce(w,a):
    target_w,ok_w,target_a,ok_a=contact
    sig=t.nn.functional.softplus
    arc=((sig(w)-target_w*w)*ok_w).sum()/ok_w.sum().clamp_min(1)
    release=((sig(a)-target_a*a)*ok_a).sum()/ok_a.sum().clamp_min(1)
    return arc+release
 def evaluate(p):
    U,w,a=voltage(p,r)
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
    if truth is not None:ce=.5*(ce+mask_ce(p))
    wr=((sig(w)-wtarget*w)*r['both']).sum()/r['both'].sum()
    hr=((sig(a)-atarget*a)*r['vis']).sum()/r['vis'].sum()
    if contact is None:
        loss=ce+wr+hr+.5*p.square().sum()/len(y)
    else:
        loss=ce+.5*(wr+hr+contact_ce(w,a))+.5*p.square().sum()/len(y)
    grad=t.autograd.grad(loss,p)[0]
    return t.cat([loss.detach().reshape(1),grad])
 params=np.array([-.5,3.,1.,.8,3.,3.,3.]+[0.]*10)
 bounds=[(None,None),(0,None),(0,None),(.0001,.9999),(0,None),(0,None),(0,None)]
 bounds+=[(0,None)if use else(0,0)for use in [cw,cb,sh,lc]]+[(None,None)if phase else(0.,0.)]
 bounds+=[(0,None)if active else (0,0)for active in [cost and mode not in ('NoLocal','NoBoth'),cost and mode not in ('NoTime','NoBoth'),design.get('smooth',False)]]
 bounds+=bounds[12:14]+[(None,None)]*width
 params=np.r_[params,np.zeros(width)]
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
 basis=np.eye(len(params))[:len(theta)]
 random=np.random.default_rng(906).standard_normal((5,len(params)));random/=np.linalg.norm(random,axis=1,keepdims=True)
 axes=np.vstack((basis,random))
 err=max(abs((obj(params+dh)[0]-obj(params-dh)[0])/2.e-5-grad) for dh,grad in zip(axes*1.e-5,axes@g))
 assert err<1.e-6
 a=minimize(obj,params,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=600,maxls=50,gtol=1.e-8,ftol=1.e-10))
 assert a.success or (a.nit==600 and np.all(np.isfinite(a.x))),a
 grads={}
 for key,values in ([] if truth is None else [('init',params),('final',a.x)]):
    h=gpu(values).requires_grad_(True);ml=mask_ce(h)
    if contact is not None:
        _,w,release=voltage(h,r)
        ml=ml+contact_ce(w,release)
    gm=cpu(t.autograd.grad(ml,h)[0])
    grads[key]=dict(loss=float(ml.detach()),grad=dict(zip(theta,gm.tolist())))

 x=gpu(a.x);u=voltage(x,r)[0]
 return dict(mask=grads,converged=bool(a.success),parameters=dict(zip(theta,a.x),beta=a.x[len(theta):].tolist()),loss=float(a.fun),steps=int(a.nit),grad_error=err,target=float(y.mean()),active=float((u>=0).double().mean()),
             bias=float((t.sigmoid(u)-y).mean()),dW=float(a.jac[7]),dB=float(a.jac[8]),dD=float(a.jac[10]))
