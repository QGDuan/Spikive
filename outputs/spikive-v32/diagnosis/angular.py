"""Read-only derivative audit of the actual incoming conductance, with the original fixed traces.
This does not train a replacement policy. Camera partitions never share feature entries."""
from sample import *
from scipy.special import expit
from pathlib import Path
import csv
def corr(a,b):
 l=a-a.mean();r=b-b.mean();return l.dot(r)/max(np.linalg.norm(l)*np.linalg.norm(r),1.e-30)
def reduce(v,n):
 return np.add.reduceat(v,np.cumsum(n)-n)
@t.inference_mode()
def trace(s):
 e=scene(s)
 a,b=View(e,A),View(e,H)
 config=load(s,'receiver')
 refs=dict(np.load(T/f'work/events/{s}.npz'))
 assert e.lock==config['source']
 probe=config['trace']['proposal']
 dst=cpu(e.g)
 obs=cpu(e.f)
 records=[]
 params={role:config['models']['Receiver']['parameters'] if role=='Receiver' else load(s,'calibration')['models']['Conditional']['parameters'] for role in ['Receiver','Conditional']}
 for u,v in [(a,b),(b,a)]:
  # Recover exact real sender IDs, t, and each receiver's inbound pulse ages.
  run=field(e,u.link,probe['edge'])
  meta=[];presyn=[];post=[];lags=[];xs=[]
  for episode in config['trace']['seeds']:
   if episode['sub']!=u.sub:continue
   seed=episode['seed'];idx=np.flatnonzero(refs['seed']==seed)
   out,(x,_,_)=u.activate(seed,probe,'V31',run,dst)
   selected=refs['pid'][idx]
   shared=cpu(u.visible&v.visible)
   launch=dst[seed][shared[dst[seed]]&out['seen'][dst[seed]].astype(bool)]
   assert (selected[:len(launch)]==launch).all()
   n0=len(launch)+(len(selected)-len(launch))//2
   src,trg,lag,num,fired,tick=prefix(e.n,dst,out,selected,n0)
   assert np.array_equal(num,refs['count'][idx]) and np.array_equal(tick,refs['tick'][idx])
   meta.append(idx);presyn.append(src);post.append(trg);lags.append(lag);xs.append(cpu(x[gpu(src)]))
  k=np.concatenate(meta);i=np.concatenate(presyn);j=np.concatenate(post);age=np.concatenate(lags);amp=np.concatenate(xs).astype('f8')
  count=refs['count'][k]
  assert np.all((dst[i]==j[:,None]).sum(1)==1)
  pos=np.argmax(dst[i]==j[:,None],1)
  sub=np.arange(len(i))
  x=cpu(u.link[gpu(i)]).astype('f8')
  xbar=cpu(v.link[gpu(i)]).astype('f8')
  ok=x>-2;ok_ref=xbar>-2;paired=ok[sub,pos]&ok_ref[sub,pos]
  common=((obs[i]&obs[j]&u.sub)>0)&((obs[i]&obs[j]&v.sub)>0)
  # Non-negative edge dissimilarity. Missing edges do not enter the normalizing set.
  diff=np.where(ok,1.-x,0.)
  d=diff[sub,pos]
  d_alt=1.-xbar[sub,pos]
  for key,m in params.items():
   q=refs['q'if key=='Receiver'else'q0'][k]
   uv=refs['u'if key=='Receiver'else'u0'][k]
   weights=field(e,u.link,m['edge'])[i].astype('f8')
   W=weights[sub,pos]
   charge=W*expit(amp*m['emit'])*np.power(m['rho'],age)
   M=reduce(charge,count)
   b=m['b']+m['pair']*(refs['x'][k]-refs['c'][k])+m['context']*refs['z'][k]
   estimate=b+m['G']*M/(1.+M)
   err=np.max(np.abs(estimate-uv))
   assert err<1.e-5
   # A direction-selective attenuation can keep the total current of each sender fixed.
   avg=(weights*diff).sum(1)/np.maximum(1.e-20,(weights*ok).sum(1))
   adjusted=d-avg
   denom=(weights*ok).sum(1)
   sc=1.e-5
   def loss(step,norm):
    A=np.exp(-step*d)
    if norm:A=A*denom/((weights*ok)*np.exp(-step*diff)).sum(1)
    field_i=reduce(A*charge,count)
    potential=b+m['G']*field_i/(1.+field_i)
    return (np.logaddexp(potential,0)-potential*q).mean()
   for normalized,D in [(0,d),(1,adjusted)]:
    derivative=reduce(charge*D,count)*m['G']/(1.+M)**2
    grad=(q-expit(estimate))*derivative
    fd=(loss(sc,normalized)-loss(-sc,normalized))/(2*sc)
    assert abs(fd-grad.mean())<1.e-8
    seedidx=refs['tick'][k]==1
    records.append(dict(scene=s,role=key,side=u.sub,normalize=normalized,
      rows=len(k),synapses=len(i),support=int(paired.sum()),both_common=int(common.sum()),
      direct_all_corr=corr(d[paired],d_alt[paired]),common_corr=corr(d[common],d_alt[common]),
      grad=float(grad.mean()),fd_error=abs(float(grad.mean()-fd)),
      early_n=int(seedidx.sum()),early=float(grad[seedidx].mean()),late=float(grad[~seedidx].mean()),mismatch=float(err)))
 assert sha(cpu(e.token))==e.lock['token']
 return records
if __name__=='__main__':
 t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(2910*2**20/t.cuda.get_device_properties(0).total_memory);t.backends.cuda.matmul.allow_tf32=False
 out=[]
 for s in all_scenes:
  batch=trace(s);out+=batch;t.cuda.empty_cache()
  print(s,np.round([r['grad']for r in batch],7),t.cuda.max_memory_reserved()//2**20,flush=True)
 with (T/'angular.csv').open('w')as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)

