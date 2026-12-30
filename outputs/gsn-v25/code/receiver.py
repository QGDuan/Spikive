"""Estimate the first-passage rule from frozen 3-D pair competitions only.
No frame, mask, object label, test query, archived feedback or other encoder enters.
"""
from paths import *
sys.path.insert(0,str(R/'ref24/code/upstream'))
import time12 as t
from scipy.special import expit,logit
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
def threshold(f,g):
 n=len(f);i=np.flatnonzero(t.dot(f,f)>.5);h=(i*2654435761)&0xffffffff
 a=g[i,h%12];b=h%n
 def hist(j,cond):
  q=t.dot(f[j],f[j])>.5;q&=cond
  y=np.histogram(t.dot(f[i[q]],f[j[q]]).clip(-1,1),256,(-1,1))[0][128:]
  return y/max(1,q.sum())
 k=np.cumsum(hist(b,b!=i)-hist(a,True)).argmax()
 return (k+1)/128 if k<127 else .85
def evidence(f,c,W,g,a,q,T):
 # Same top-3 mutual context and task statistic as query14 and task in core.cjs.
 K=len(W);h=np.bincount(c,minlength=K);h[0]=0
 F=t.unit(np.array([np.bincount(c,weights=p,minlength=K) for p in f.T]).T)
 F[0]=0; A=W.astype('f8')/255;vol=(A*A)@h
 order=np.argsort(vol,kind='stable');z=np.zeros_like(vol)
 z[order]=(h[order].cumsum()-.5*h[order])/sum(h)
 bins=np.array([np.bincount(r,weights=h,minlength=256)for r in W])[:,::-1]
 tp=(bins*np.arange(255,-1,-1)/255).cumsum(1)
 cut=(tp/np.maximum(1e-12,tp[:,[-1]]+bins.cumsum(1))).max(1)
 u=c[a];v=c[q];base=np.zeros(len(q))
 for st in range(0,len(a),512):
  sl=slice(st,st+512);m=u[sl]
  ranking=np.exp((f[a[sl]].astype('f8')@F.T-1)/(1-T))*A[m]*A[:,m].T
  ix=np.argpartition(-ranking,2,axis=1)[:,:3]
  val=np.take_along_axis(ranking,ix,axis=1)
  base[sl]=(val*A[ix,v[sl,None]]).sum(1)/np.maximum(val.sum(1),1e-20)
 base[u==v]=1.
 sim=t.dot(f[a],f[q]).clip(-1,1)
 p=.75*base**2/(base**2+(1-base)**2)+.25*expit((sim-T)*4/max(.05,1-T))
 p=expit(logit(p)+(1-2*cut[u])*(1-2*z[u])*np.minimum(1.,2*base))
 # Receiver-specific persistence from its own outgoing vs reciprocal contacts.
 j=c[g[q]];agree=1+np.sqrt(A[v[:,None],j]*A[j,v[:,None]]).sum(1)
 trust=agree/(2+(j>0).sum(1))
 return np.c_[np.ones(len(p)),2*p-1,sim],trust,base
def design(X,M,rho):
 m=(M*(np.asarray(rho).reshape(-1,1)**np.arange(M.shape[1]))).sum(1)
 return np.c_[X,m/(1+m)]
def balance(y):
 return np.where(y>0,.5/y.mean(),.5/(1.-y.mean()))
def fit(D,A,y,cap,w0,conf,strength):
 # Relative competitions train first passage. They are not absolute object labels.
 # Only calibrate the necessary envelopes on feature-consistent, non-abstaining pairs.
 # Pairs with ambiguous random views and W=0 positives give no positive constraint.
 y=y.astype('f8');b=balance(y);bound=A[conf].copy();bound[:,-1]=y[conf]*cap[conf]/(1+cap[conf])
 X=np.vstack([D,bound]); Y=np.r_[y,y[conf]];weight=np.r_[b,strength*balance(y[conf])]
 def obj(w):
  v=X@w
  err=(expit(v)-Y)*weight
  return np.logaddexp(0,(1-2*Y)*v)@weight+.5*w[1:]@w[1:],X.T@err+np.r_[0.,w[1:]]
 # When the address posterior is exactly zero, even the strongest possible optical
 # feature vote contributes at most 1/4. Keep zero-support at/below the ceiling.
 normal=np.array([1.,-.5,1.,1.])
 r=minimize(obj,w0[:4],jac=True,bounds=[(None,None)]+[(0,None)]*3,method='L-BFGS-B',options={'ftol':1e-12,'maxiter':250})
 assert r.success
 if r.x@normal>0:
  f=lambda u:np.r_[.5*u[0]-u[1]-u[2],u]
  def constrained(u):
   value,d=obj(f(u));return value,d[1:]+d[0]*np.array([.5,-1.,-1.])
  r=minimize(constrained,w0[1:4],jac=True,bounds=[(0,None)]*3,method='L-BFGS-B',options={'ftol':1e-12,'maxiter':250})
  assert r.success
  x=f(r.x)
 else:x=r.x
 return np.r_[x,w0[4]]
def stats(y,V,cap,w):
 b=V[:,:3]@w[:3];F=V@w[:4];hi=b+w[3]*cap/(1+cap)
 return dict(bce=float(np.logaddexp(0,(1-2*y)*F)@balance(y)/len(F)),
  tpr=float((F[y>0]>=0).mean()),fpr=float((F[y==0]>=0).mean()),
  impossible_pos=float((hi[y>0]<0).mean()),permissive_neg=float((b[y==0]>=0).mean()),
  zero_upper=float(w[0]-.5*w[1]+w[2]+w[3]))
def run(pair):
 s,te=pair;k=f'{s}_{te}';x,f,_,meta=inputs(s,te)
 native='--native' in sys.argv;root=M/('native' if native else 'refit')
 g=np.fromfile(root/'adj'/(te if native else '')/f'{s}.adj','<u4').reshape(-1,12)
 with np.load(M/('own' if native else 'links')/f'{k}.npz')as z:c,W=z['codes'],z['F25']
 rec=read(root/f'time12/{k}.json')
 assert rec['adj_sha']==sha(g) and rec['xyz_sha']==sha(x) and rec['feature_sha']==sha(f)
 w0=np.array(rec['w']);f=t.unit(f);f.setflags(write=False)
 count=rec['receivers'];X,J,y,fold,q=t.trials(x,f,g,count,np.random.default_rng(t.SEED))
 train=fold!=0;test=~train
 assert rec['q_train_sha']==sha(q[train]) and rec['q_hold_sha']==sha(q[test])
 rng=np.random.default_rng(t.SEED);valid=np.flatnonzero(t.dot(f,f)>.5)
 base=rng.choice(valid,count,replace=False);a,b=t.pairs(x,base,valid,rng)
 tag=np.zeros(len(x),'i4');tag[base]=a;a=tag[q]
 assert np.allclose(t.dot(f[q],f[a]),X[:,2])
 T=threshold(f,g);A,r,basevote=evidence(f,c,W,g,a,q,T)
 rho=w0[4];local=r*rho/(r*rho+(1-r)*(1-rho))
 # 12 potential sources in this training problem. Runtime also counts reverse and ring edges.
 cap=(((1+t.dot(f[q,None],f[g[q]]).clip(-1,1))/2)*(c[g[q]]!=0)).sum(1)
 orig=design(X,J,rho);actual=design(A,J,local)
 conf=((y>0)&(X[:,1]>0)&(X[:,2]>=T)&(basevote>0))|((y==0)&(X[:,1]<0)&(X[:,2]<T))
 # The two envelope states are endpoints among k+1 possible local input counts.
 # Use them as weak calibration data, not as additional supervised examples.
 lam=2/(1+g.shape[1]) if native else 1.
 w=fit(orig[train],actual[train],y[train],cap[train],w0,conf[train],lam)
 full=fit(orig[train],actual[train],y[train],cap[train],w0,conf[train],1.)
 def report(x):
  return dict(projected=stats(y[test],orig[test],cap[test],x),native=stats(y[test&conf],actual[test&conf],cap[test&conf],x))
 metrics=dict(scene=s,teacher=te,feature=meta['feature_sha'],W=sha(W),codes=sha(c),threshold=T,eligible_train=int((train&conf).sum()),eligible_hold=int((test&conf).sum()),
              receiver_train=sha(q[train]),receiver_hold=sha(q[test]),valid=int(test.sum()),w0=w0.tolist(),w=w.tolist(),
              before=report(w0),after=report(w),envelope_weight=lam,full=report(full),wfull=full.tolist())
 write(M/('receiver' if native else 'calib')/f'{k}.json',metrics)
 print(k,w.round(3),[round(z,4) for z in metrics['after']['native'].values()],flush=True)
 return metrics
if __name__=='__main__':
 with ProcessPoolExecutor(5)as pool:
  rows=list(pool.map(run,TAGS));write(R/'metrics'/('own_receiver.json' if '--native' in sys.argv else 'receiver.json'),rows)
