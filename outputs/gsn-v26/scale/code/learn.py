"""Size-aware, jointly optimized threshold and pulse gain. Post-primary hypothesis, no image supervision."""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[2]/'code'))
from trials import *
J=R/'scale'
def design(h):
 q,a,k,B,P,Q,conf,m,imp,y,u,z=h['data'];tr=h['train']
 code=(a.astype('i4')*K+k).astype('i4')
 e=Q+P*(1-Q)
 pairs=np.unique(code[tr&(e>0)])
 table=np.full(K*K,len(pairs),'i4');table[pairs]=np.arange(len(pairs))
 loc=table[code]
 # Expected rank of the mass of a randomly selected Gaussian's response.
 # Compact support asks for BOTH short-range agreement and compatible seed feature.
 # Larger effective populations put more mass on the cross-surface sweep.
 expected=(1.-z)*odds(P)*u+z*y
 X=np.c_[Q*(1-P),P*(1-Q),P*Q]
 X=np.column_stack([X*(1-z[:,None]),X*z[:,None]])
 context=np.c_[z,(1-u)*(1-z),(1-u)*z]
 wt=e[tr]/sum(e[tr])
 mean=np.r_[wt@context[tr],np.bincount(k[tr],wt,minlength=K)]
 return pairs,loc,mean,X,context,expected,e
def task(h,d,sel):
 G=h['w'][3];pairs,lookup,mean,X,context,expected,e=d;L=len(pairs)
 q,a,k,B,P,Q,conf,m,imp,raw,u,z=(v[sel] for v in h['data']);loc=lookup[sel]
 X=X[sel];C=context[sel];e=e[sel];y=expected[sel]
 n=len(q);obs=imp>0;total=m/(1+m)
 count=6+L+3+K
 def objective(v,report=False):
  w=X@v[:6]+e*np.r_[v[6:6+L],0][loc]
  gain=2*G*expit(2*w/G)
  b=v[6+L:];bias=e*(C@b[:3]+b[3+k.astype('i4')]-mean@b)
  U=(B+bias)[:,None]+gain[:,None]*total
  logS=-(np.logaddexp(0,U)*obs).sum(1);hit=np.maximum(1e-30,-np.expm1(logS))
  cost=-(y*np.log(hit)+(1-y)*logS)
  if report:
   f=((U>=0)&obs).any(1)
   return dict(n=n,nll=float(cost.mean()),positive=float(y.mean()),pred=float(hit.mean()),brier=float(np.mean((y-hit)**2)),
    base=float(np.mean(bias)),avg_gain=float(gain.mean()),fire=float(f.mean()),
    low_bias=float(bias[z<=.5].mean()),high_bias=float(bias[z>.5].mean()),
    held_pairs=int((loc==L).sum()),false=float((f@(1-y))/(1-y).sum()),recall=float((f@y)/y.sum()))
  du=(1-y/hit)[:,None]*expit(U)*obs
  grad=np.empty_like(v);dw=(du*total).sum(1)*(gain/G)*(2-gain/G)
  grad[:6]=X.T@dw
  grad[6:6+L]=np.bincount(loc,dw*e,minlength=L+1)[:L]
  db=du.sum(1)*e
  grad[6+L:]=np.r_[C.T@db,np.bincount(k,db,minlength=K)]-mean*db.sum()
  return (cost.sum()+.5*v@v)/n,(grad+v)/n
 return objective,count
def run(pair):
 start=time.perf_counter();h=trials(*pair);tag=h['tag'];d=design(h);pairs,_,mean,*_=d;L=len(pairs)
 data=dict(tag=tag,source=sha(h['data'][0][h['train']]),test=sha(h['data'][0][h['valid']]),pairs=L,prepare=time.perf_counter()-start,
  feature=h['feature'],codes=h['codes'],scale=h['scale'],prior=h['prior'],G=h['w'][3])
 assert data['source']==read(M/f'gates/{tag}.json')['train_ids']
 obj,count=task(h,d,h['train']);test,_=task(h,d,h['valid']);init=np.zeros(count)
 rng=np.random.default_rng(202612);epsilon=1e-5;x=rng.normal(0,.3,count)
 _,grad=obj(x);err=[]
 for lo,hi in [(0,6),(6,6+L),(6+L,9+L),(9+L,count)]:
  a=np.zeros(count);a[lo:hi]=rng.normal(size=hi-lo);a/=np.linalg.norm(a)
  fd=(obj(x+a*epsilon)[0]-obj(x-a*epsilon)[0])/(2*epsilon)
  err.append(abs(fd-grad@a));assert err[-1]<1e-7
 res=minimize(obj,init,jac=True,method='L-BFGS-B',options={'maxiter':360,'ftol':1.e-11,'gtol':1.e-8,'maxcor':10})
 assert res.success,(tag,res.message)
 v=res.x;b=v[6+L:];values=dict(keys=pairs,edge=v[6:6+L],shared=v[:6],bias=b[3:]-(mean@b),context=b[:3])
 np.savez_compressed(J/f'models/{tag}_ScaleWB.npz',**values)
 train=obj(v,True);held=test(v,True)
 assert abs(train['base'])<1e-10
 data['ScaleWB']=dict(n=count,it=res.nit,train=train,held=held,elapsed=time.perf_counter()-start,fd=max(err),
  scalars=v[:6].tolist(),context=b[:3].tolist(),bias_sd=float(np.std(b[3:])),pair_sd=float(np.std(v[6:6+L])),
  grad=float(np.abs(res.jac).max()),checksum={k:sha(v)for k,v in values.items()})
 write(J/f'models/{tag}.json',data)
 print(tag,res.nit,round(held['low_bias'],3),round(held['high_bias'],3),round(held['nll'],4),flush=True)
 return data
if __name__=='__main__':
 with ProcessPoolExecutor(5)as pool:write(J/'fit.json',list(pool.map(run,TAGS)))
