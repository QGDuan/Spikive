"""Fitted event-trigger controls. Reads only the frozen 3-D field, never any evaluation information."""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[2]/'code'))
from trials import *
J=R/'joint'
ARMS=['GlobalB','PairW','JointWB','DendWB']
def design(h):
 q,a,k,B,P,Q,conf,m,imp,y=h['data'];tr=h['train']
 code=(a.astype('i4')*K+k).astype('i4')
 # Only previously encountered, supported directed pairs receive residual parameters.
 e=Q+P*(1-Q)
 pairs=np.unique(code[tr&(e>0)])
 table=np.full(K*K,len(pairs),'i4');table[pairs]=np.arange(len(pairs))
 loc=table[code]
 weight=np.bincount(k[tr],e[tr],minlength=K);weight/=weight.sum()
 return pairs,loc,weight
def task(h,d,method,sel):
 G=h['w'][3];pairs,lookup,w=d;L=len(pairs)
 q,a,k,B,P,Q,conf,m,imp,y=(z[sel] for z in h['data']);loc=lookup[sel]
 X=np.column_stack([Q*(1-P),P*(1-Q),P*Q]);e=X.sum(1)
 n=len(q);obs=imp>0;total=m/(1+m);gap=imp/(1+imp)-total
 joint=method in ARMS[2:];dend=method=='DendWB';globalB=method=='GlobalB'
 assert G>0 and np.all(gap<=1e-10)
 count=1 if globalB else 3+L+joint*K+dend*(K+2)
 def objective(v,report=False):
  if globalB:
   bias=v[0];gain=np.full(n,G);mix=np.zeros(n)
  else:
   raw=X@v[:3]+e*np.r_[v[3:3+L],0][loc]
   gain=2*G*expit(2*raw/G)
   bias=0.
   if joint:
    b=v[3+L:3+L+K];bias=e*(b[k]-w@b)
   mix=expit(v[-K-2]+v[-K-1]*conf+v[-K:][k])if dend else np.zeros(n)
  z=total+mix[:,None]*gap
  U=(B+bias)[:,None]+gain[:,None]*z
  logS=-(np.logaddexp(0,U)*obs).sum(1);hit=np.maximum(1e-30,-np.expm1(logS))
  cost=-(y*np.log(hit)+(1-y)*logS)
  if report:
   fired=(U>=0)&obs;anyfire=fired.any(1)
   i=np.arange(n);j=fired.argmax(1)
   now=(B+bias)+gain*imp[i,j]/(1+imp[i,j])
   return dict(n=n,nll=float(cost.mean()),positive=float(y.mean()),pred=float(hit.mean()),brier=float(np.mean((y-hit)**2)),
    base=float(np.mean(bias)),avg_gain=float(gain.mean()),fire=float(anyfire.mean()),cross=int((anyfire&(now<0)).sum()),
    held_pairs=int((loc==L).sum()),false=float((anyfire@(1-y))/(1-y).sum()),recall=float((anyfire@y)/y.sum()))
  du=(1-y/hit)[:,None]*expit(U)*obs
  if globalB:grad=np.array([du.sum()])
  else:
   # Same event error feeds the pair, receptor and optional temporal branch.
   grad=np.empty_like(v);dw=(du*z).sum(1)*(gain/G)*(2-gain/G)
   grad[:3]=X.T@dw
   grad[3:3+L]=np.bincount(loc,dw*e,minlength=L+1)[:L]
   if joint:
    db=du.sum(1)*e
    grad[3+L:3+L+K]=np.bincount(k,db,minlength=K)-w*db.sum()
   if dend:
    dm=(du*gap).sum(1)*gain*mix*(1-mix)
    grad[-K-2]=dm.sum();grad[-K-1]=dm@conf;grad[-K:]=np.bincount(k,dm,minlength=K)
  return (cost.sum()+.5*v@v)/n,(grad+v)/n
 return objective,count
def run(pair):
 start=time.perf_counter();h=trials(*pair);tag=h['tag'];d=design(h);pairs,lookup,w=d;L=len(pairs)
 data=dict(tag=tag,source=sha(h['data'][0][h['train']]),test=sha(h['data'][0][h['valid']]),pairs=L,prepare=time.perf_counter()-start,
  feature=h['feature'],codes=h['codes'],scale=h['scale'],prior=h['prior'],G=h['w'][3])
 assert data['source']==read(M/f'gates/{tag}.json')['train_ids']
 for method in ARMS:
  before=time.perf_counter()
  obj,count=task(h,d,method,h['train']);test,_=task(h,d,method,h['valid']);init=np.zeros(count)
  if pair==TAGS[0]:
   rng=np.random.default_rng(202612);epsilon=1e-5;x=rng.normal(0,.3,count)
   _,grad=obj(x)
   for _ in range(5):
    a=rng.normal(size=count);a/=np.linalg.norm(a)
    fd=(obj(x+a*epsilon)[0]-obj(x-a*epsilon)[0])/(2*epsilon)
    assert abs(fd-grad@a)<1e-7,(fd,grad@a,method)
  res=minimize(obj,init,jac=True,method='L-BFGS-B',options={'maxiter':280,'ftol':1.e-11,'gtol':1.e-8,'maxcor':10})
  assert res.success,(tag,res.message)
  v=res.x;g=method=='GlobalB';joint=method in ARMS[2:];dend=method=='DendWB'
  b=np.zeros(K);temporal=np.zeros(K+2)
  if joint:
   raw=v[3+L:3+L+K];b=raw-w@raw;assert abs(b@w)<1e-12
  if dend:temporal=v[-K-2:]
  values=dict(keys=pairs,edge=v[3:3+L] if not g else np.zeros(0),shared=v[:3] if not g else np.zeros(3),
   bias=b,temporal=temporal,offset=v[0:1] if g else np.zeros(1))
  np.savez_compressed(J/f'models/{tag}_{method}.npz',**values)
  train=obj(v,True);held=test(v,True)
  if joint:assert abs(train['base'])<1e-11
  data[method]=dict(n=count,it=res.nit,train=train,held=held,elapsed=time.perf_counter()-before,
    scalars=values['shared'].tolist(),offset=float(values['offset'][0]),bias_sd=float(np.std(b[w>0])),
    pair_sd=float(np.std(v[3:3+L])) if not g else 0.,grad=float(np.abs(res.jac).max()),temporal=temporal[:2].tolist(),
    checksum={k:sha(v)for k,v in values.items()})
 write(J/f'models/{tag}.json',data)
 print(tag,L,*(round(data[m]['held']['nll'],4)for m in ARMS),round(time.perf_counter()-start,1),flush=True)
 return data
if __name__=='__main__':
 with ProcessPoolExecutor(6)as pool:write(J/'fit.json',list(pool.map(run,TAGS)))
