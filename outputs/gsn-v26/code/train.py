"""Single-field first-spike learning. Reads geometry/feature and self-generated 3-D votes, never cameras or prompts."""
from paths import *
from concurrent.futures import ProcessPoolExecutor
from field import base
from receiver import t,expit,minimize
K=2048
def odds(x):return x*x/np.maximum(x*x+(1-x)**2,1e-10)
def trials(s,te):
 tag,x,f,z,g,c,W,rec=base(s,te);n=len(x);w=np.array(rec['w']);b,beta,gamma,G,rho=w
 with np.load(M/f'surface/{tag}.npz')as pack:wide,labels=pack['scale'],pack['labels']
 T=rec['threshold'];rng=np.random.default_rng(120126)
 # Stratification covers the union of two scales and a size-matched geometric background.
 # Each receiver is drawn once, so its evaluation fold is absent from receiver updates.
 valid=np.flatnonzero(c);q=rng.choice(valid,65536,replace=False);k=c[q]
 order=np.argsort(c,kind='stable');mass=np.bincount(c,minlength=K);start=mass.cumsum()-mass
 # A random exemplar per address is shared by its training queries. No image positions.
 rep=order[np.minimum(n-1,start+(rng.random(K)*mass).astype('i8'))];rep[mass==0]=0
 fw=W.astype('f8')/255;X=wide.astype('f8')/255;mass[0]=0
 # Sample from direct and shared-response support, including ambiguous low-weight pairs.
 prior=np.maximum(fw,X);prob=np.sqrt(prior).T*mass[None,:]**.5
 prob[:,0]=0;prob=prob.cumsum(1);prob/=np.maximum(1.e-12,prob[:,[-1]])
 keys=rng.random(len(k));a=np.empty_like(k)
 by=np.argsort(k,kind='stable');cuts=np.r_[0,np.cumsum(np.bincount(k,minlength=K))]
 for j in np.flatnonzero(np.diff(cuts)):a[by[cuts[j]:cuts[j+1]]]=np.searchsorted(prob[j],keys[by[cuts[j]:cuts[j+1]]])
 l=rng.integers(0,12,size=len(q));near=c[g[q,l]]
 a=np.where((rng.random(len(k))<.5)&(near!=0)&(near!=k),near,a)
 assert (a>0).all() and (a<K).all()
 seed=rep[a];assert (c[seed]==a).all()
 # Recover the frozen V25 reciprocal posteriors for the exemplar queries exactly up to float rounding.
 F=t.unit(np.array([np.bincount(c,weights=p,minlength=K)for p in f.T]).T);F[0]=0
 link=fw*fw.T*np.exp((f[rep].astype('f8')@F.T-1)/(1-T))
 ix=np.argpartition(-link,2,axis=1)[:,:3];val=np.take_along_axis(link,ix,axis=1)
 post=((fw[ix]*val[:,:,None]).sum(1)/np.maximum(val.sum(1,keepdims=True),1.e-20)).astype('f4')
 np.fill_diagonal(post,1.);r=post[a,k]
 vol=(fw*fw)@mass;rank=np.argsort(vol,kind='stable');percent=np.zeros(K)
 percent[rank]=(mass[rank].cumsum()-.5*mass[rank])/sum(mass)
 bins=np.array([np.bincount(row,weights=mass,minlength=256)for row in W])[:,::-1]
 tp=(bins*np.arange(255,-1,-1)/255).cumsum(1);cut=(tp/np.maximum(1.e-12,tp[:,[-1]]+bins.cumsum(1))).max(1)
 cs=t.dot(f[q],f[seed]).clip(-1,1)
 u=expit((cs-T)*4/max(.05,1-T))
 p=.75*odds(r)+.25*u
 z=(1-2*cut[a])*(1-2*percent[a])*np.minimum(1,2*r)
 p=(p/(p+(1-p)*np.exp(-z))).astype('f4').astype('f8')
 B=b+beta*(2*p-1)+gamma*cs
 delta=1.5*beta*(odds(X[a,k])-odds(fw[a,k]))
 # Tonic surround and seed-dependent discrepancy. This is inhibitory divisive current, not a negative delayed event.
 nb=g[q];v=c[nb];sim=(1+t.dot(f[q,None],f[nb]).clip(-1,1))*.5
 
 # Presynaptic disagreement: expansion and withdrawal compete on different branches.
 # The conductance input is pooled only on a supported dendrite.
 evidence=X[a,k]
 direct=fw[a,k]
 shunt=direct*(1.-(X[a[:,None],v]*(v>0)).sum(1)/np.maximum((v>0).sum(1),1))
 mismatch=direct*(1.-evidence)
 recruit=evidence
 h=(1.+(np.sqrt(fw[k[:,None],v]*fw[v,k[:,None]])*(v>0)).sum(1))/(2+(v>0).sum(1))
 leak=rho*h/(rho*h+(1-rho)*(1-h))
 # Cross-fit edge folds: a held contact split supplies desired receiver membership.
 # Which neighbouring sources are excited is estimated from the other split.
 fold=rng.integers(2,size=len(q));local=labels[fold[:,None],a[:,None],v]*(v!=0)
 y=labels[1-fold,a,k].astype('f8')
 conn=(sim**2)*(v>0)
 # Boundary supervision through independent local weighted votes (not an external partition).
 neigh=labels[1-fold[:,None],a[:,None],v]
 
 y=(y+(conn*neigh).sum(1))/(1+conn.sum(1))
 # Prefix arrivals, including failures and asymmetric attenuation. Nearest sources to the seed precede the receiver.
 dist=np.linalg.norm(x[nb]-x[seed,None],axis=2)
 radius=np.maximum(np.linalg.norm(x[nb[:,6]]-x[q],axis=1),1.e-9)
 advance=(np.linalg.norm(x[q]-x[seed],axis=1)[:,None]-dist)/radius[:,None]
 live=(local>0)&(advance>=0)&(rng.random(nb.shape)>rng.random((len(q),1)))
 # Condition on first contact. A subthreshold isolated input is informative even if there are no active neighbours.
 first=(advance+2*local+sim+4*live-20*(v==0)).argmax(1)
 rows=np.arange(len(q));live[rows,first]=True
 ages=np.floor(np.clip(advance+rng.random(nb.shape),0,6)).astype('i4')
 lag=np.maximum(0,np.where(live,ages,0).max(1)[:,None]-ages)
 amp=sim*np.where(np.arange(12)<4,1.,sim)
 impulses=np.zeros((len(q),7));np.add.at(impulses,(rows[:,None],lag),live*amp)
 cnt=(impulses>0).sum(1)
 m=impulses.copy()
 for j in range(1,7):m[:,j]+=m[:,j-1]*leak
 # Training reports the marginal likelihood of an event by the end of the prefix.
 # The leak is inherited from the native time policy, not a fit to the click benchmark.
 take=(q!=seed)&(cnt>0)&(v>0).any(1)
 train=(rng.permutation(len(q))%5!=0)&take
 return dict(tag=tag,w=w,feature=sha(f),codes=sha(c),xyz=sha(x),prior=sha(W),scale=sha(wide),T=T,
  data=(q,a,k,B,delta,recruit,mismatch,shunt,m,impulses>0,y),train=train,valid=take&~train)
def make_objective(arr,sel,G):
 q,a,k,B,d,rc,mm,conf,m,obs,y=(v[sel]for v in arr);n=len(y)
 # The mean of source- and receiver-centred variables is regularized toward zero.
 def obj(v,report=False):
  offset,inh,eta=v[:3];r=v[3:3+K];local=v[3+K:]
  # Homeostatic bound: dendritic context can shift threshold by
  # at most one saturating somatic current. No additive gain at null support.
  h=np.tanh((offset*rc-inh*mm+local[k]*(rc+mm))/G)
  base=B+G*h+r[a]*d
  den=1+m+eta*conf[:,None]
  U=base[:,None]+G*m/den
  # First-spike likelihood, log P(no spike through all nonempty ticks).
  logS=-(np.logaddexp(0,U)*obs).sum(1)
  hit=-np.expm1(logS);hit=np.maximum(hit,1.e-30)
  loss=-(y*np.log(hit)+(1-y)*logS)
  if report:
   return dict(n=n,nll=float(loss.mean()),positive=float(y.mean()),spike=float(hit.mean()),brier=float(np.mean((y-hit)**2)),
    first=float((((U>=0)&obs).any(1)).mean()),multitick=int((obs.sum(1)>1).sum()))
  du=(1-y/hit)[:,None]*expit(U)*obs;g=du.sum(1)
  gh=g*(1-h*h)
  deriv=np.r_[gh@rc,-gh@mm,-G*((du*m/(den**2)).sum(1)@conf),
   np.bincount(a,g*d,minlength=K),np.bincount(k,gh*(rc+mm),minlength=K)]
  # Unit-scale logit prior. One unit of precision per parameter shrinks sparse addresses.
  penalty=np.r_[np.array([1.,1.,1.]),np.ones(K),np.ones(K)]
  return (loss.sum()+.5*(v*penalty)@v)/n,(deriv+penalty*v)/n
 return obj
def fit(pair):
 start=time.monotonic();h=trials(*pair);tag=h['tag'];arr=h.pop('data');train=h.pop('train');val=h.pop('valid');w=h['w']
 init=np.zeros(3+2*K);G=w[3];obj=make_objective(arr,train,G);held=make_objective(arr,val,G)
 # A centred receptor offset can be inhibitory or excitatory. Preserve the zero-support ceiling by construction at runtime.
 bounds=[(0,None),(0,None),(0,None)]+[(0,1)]*K+[(None,None)]*K
 result=minimize(obj,init,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':160,'ftol':1e-11,'gtol':1e-8,'maxcor':10})
 assert result.success and np.isfinite(result.x).all(),result.message
 v=result.x;r=v[3:3+K];B=v[3+K:]
 if pair==TAGS[0]:
  rng=np.random.default_rng(260001);eps=1e-5;probe=v*.8+.1
  a,grad=obj(probe)
  for _ in range(5):
   u=rng.normal(size=len(v));u/=np.linalg.norm(u)
   fd=(obj(probe+eps*u)[0]-obj(probe-eps*u)[0])/(2*eps)
   assert abs(fd-u@grad)<1e-7,(fd,u@grad)
 out=M/'gates';out.mkdir(exist_ok=True)
 spare=v.copy();spare[2]=0
 h.update(w=w.tolist(),n_train=int(train.sum()),train_ids=sha(arr[0][train]),valid_ids=sha(arr[0][val]),
    n_iter=int(result.nit),before=held(init,True),after=held(v,True),no_shunt=held(spare,True),
    offset=float(v[0]),inhibition=float(v[1]),shunt=float(v[2]),row=sha(r),bias=sha(B),
    row_mean=float(r.mean()),row_active=int((r>0).sum()),B_sd=float(B.std()),sec=time.monotonic()-start)
 np.savez(out/f'{tag}.npz',row=r,bias=B)
 write(out/f'{tag}.json',h)
 print(tag,result.nit,np.round(v[:3],3),round(r.mean(),3),round(B.std(),3),round(h['before']['nll'],3),round(h['after']['nll'],3),round(h['sec'],1),flush=True)
 return h
if __name__=='__main__':
 with ProcessPoolExecutor(5)as p:write(R/'metrics/fit.json',list(p.map(fit,TAGS)))
