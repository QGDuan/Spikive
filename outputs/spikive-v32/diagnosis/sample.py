"""Rebuild receiver event records from the frozen 15 training grids. No validation ray or reference is used."""
from pathlib import Path
import sys,os,csv
T=Path(__file__).resolve().parent
V=T.parents[1]/'spikive-v31'
sys.path.insert(0,str(V/'free/code'))
from train31 import *
def guard(event,args):
 if event!='open':return
 p,_,flags=args
 if not isinstance(p,str):return
 p=Path(p).absolute()
 if flags&(os.O_WRONLY|os.O_RDWR):
  if '/outputs/'in str(p) and not p.is_relative_to(T):raise PermissionError(str(p))
 elif any(k in str(p)for k in ['/judge/','/references/','/masked/','/predictions/','/receiver/new','/calibration/new']):raise PermissionError(str(p))
sys.addaudithook(guard)
class View(Context):
 def __init__(self,e,sub):
  super().__init__(e,t.zeros((61440,1),device='cuda'),sub,'Conditional')
  self.angles=t.tensor([j for j in range(15)if 1<<j&sub],device='cuda')
 def inputs(self,seed):
  x=self.e.sim(self.i,self.i.new_full(self.i.shape,seed),self.sub)
  ok=self.visible&(self.i!=seed)&(x>-2)
  n=ok.sum()
  R=t.where(n>0,t.where(ok,x,0.).sum()/n.clamp_min(1),self.mean)
  D=self.wide[seed]
  self.correction=(self.center[seed]-.5*(D+R+self.sd))/self.sd
  return x,self.center[seed],(D-self.pop)-(R-self.mean)
 def extra(self,seed,post,x):
  idx=self.e.g[post]
  valid=self.visible[idx]&(x[idx]>-2)
  def avg(y,ok=valid):
   return (y*ok).sum(1)/ok.sum(1).clamp_min(1)
  dx=x[idx]-x[post,None]
  # In-camera comparison requires query, receiver and neighbour to share the same camera.
  v=self.angles;g=self.e.obs
  qa=g[seed,v];rows=g[post][:,v]
  nbr=g[idx][:,:,v]
  good=(rows>=0)&(qa>=0)
  supported=(nbr>=0)&good[:,None,:]
  local=self.e.tab[v,qa%4096,nbr%4096]
  own=self.e.tab[v,qa%4096,rows%4096]
  n=supported.sum(2);on=n>0
  d=local-own[:,None]
  mean=(d*supported).sum(2)/n.clamp_min(1)
  neg=(-dx).relu()
  # Across completely disjoint input subfolds compare only the same physical (q,j,k) triple.
  a,b=supported[:,:,::2],supported[:,:,1::2]
  valid2=(a.sum(2)>0)&(b.sum(2)>0)
  d1=(d[:,:,::2]*a).sum(2)/a.sum(2).clamp_min(1)
  d2=(d[:,:,1::2]*b).sum(2)/b.sum(2).clamp_min(1)
  direct=self.link[post]
  # Variation across the incoming view support and the graph neighbourhood.
  x2=avg(dx.relu())
  neg2=avg(neg)
  return dict(h=x2,rev=neg2,signed=(x2-neg2)*.5,spread=(x2+neg2)*.5,
   camera=avg(mean.relu(),on),persistent=avg(t.minimum(d1,d2).relu(),valid2),
   absolute=avg(t.minimum(d1.abs(),d2.abs())*(d1.sign()==d2.sign()),valid2),
   interface=avg((1.-direct).clamp_min(0),valid&(direct>-2)),views=good.sum(1),
   shared=on.sum(1),repeated=valid2.sum(1),support=valid.sum(1),
   mean_neighbour=x[post]+x2-neg2,sigma=self.sd.expand(len(post)))
def gather_replay(u,v,dst,seeds,probe,rng):
 e=u.e
 w=field(e,u.link,probe['edge'])
 shared=cpu(u.visible&v.visible)
 records=defaultdict(list);logs=[]
 for seed in seeds:
  seed=int(seed);out,(x,c,z)=u.activate(seed,probe,'V31',w,dst)
  ok=shared & out['seen'].astype(bool);ok[seed]=False
  immediate=dst[seed][ok[dst[seed]]];ok[immediate]=False
  rest=np.flatnonzero(ok)
  later=rng.choice(rest,min(320-len(immediate),len(rest)),replace=False)
  ix=np.r_[immediate,later]
  if not len(ix):continue
  senders,targets,age,num,fired,tick=prefix(e.n,dst,out,ix,len(immediate)+len(later)//2)
  post,src,term=gpu(ix),gpu(senders),gpu(targets)
  y,d,_=v.inputs(seed)
  angle=unit(e.x[e.g[src]]-e.x[src,None])
  aim=unit(e.x[term]-e.x[src])
  coeff=(1+(angle*aim[:,None,:]).sum(-1).clamp(-1.,1.))**3
  coeff/=coeff.sum(-1,keepdim=True).clamp_min(1.e-12)
  pack=dict(x=x[post],c=c.expand(len(ix)),z=z.expand(len(ix)),tick=gpu(tick),fired=gpu(fired),count=gpu(num),lag=gpu(age),emission=x[src],row=coeff,
      contacts=u.link[src],y=(y[post]-d)/v.sd,offset=v.correction.expand(len(ix)),exposure=y[src]/v.sd,match=v.link[src]/v.sd,valid=v.visible[src],
      reliability=(u.link[src]>-2)&(v.link[src]>-2),pid=post,seed=t.full_like(post,seed),side=t.full_like(post,u.sub))
  pack.update(u.extra(seed,post,x));pack.update({'alt_'+k:val for k,val in v.extra(seed,post,y).items()})
  for k,val in pack.items():records[k].append(val)
  logs.append(dict(seed=seed,rows=len(ix),edges=len(src),fired=len(out['ids']),events=out['events'],sub=u.sub))
 return records,logs
def load(s,case):
 h=V/case
 path=h/f'models/{s}.json'
 assert hd(path)==read(h/'freeze.json')['models'][s]
 return read(path)
@t.inference_mode()
def sample(s):
 cfg=load(s,'receiver');model=cfg['models']['Receiver'];m=model['parameters']
 assert m['inhibit']==0
 alt=load(s,'calibration')
 e=scene(s);assert cfg['source']==alt['source']==e.lock
 a,b=View(e,A),View(e,H)
 probe=init(a);probe['context']=0.
 rng=np.random.default_rng(310407)
 ids=rng.choice(np.flatnonzero(cpu(a.visible&b.visible)),32,replace=False)
 u,i=gather_replay(a,b,cpu(e.g),ids[::2],probe,rng)
 v,j=gather_replay(b,a,cpu(e.g),ids[1::2],probe,rng)
 assert i+j==cfg['trace']['seeds']==alt['trace']['seeds']
 r={k:t.cat(u[k]+v[k])for k in u}
 r={k:val.double() if val.dtype==t.float32 or k=='lag' else val for k,val in r.items()}
 assert len(r['x'])==cfg['trace']['rows']
 def integrate_m(p):
  return logit(gpu(np.asarray([p[k]for k in KEYS])),r)
 assert t.equal(integrate_m(probe)>=0,r['fired'])
 latent=teach(r)['latent']
 before=r['y']+r['offset']+latent-.5
 base=integrate_m(alt['models']['Conditional']['parameters'])
 u0=integrate_m(m)
 q0=t.sigmoid(before);q=t.sigmoid(before-r['alt_h']/r['alt_sigma']);p=t.sigmoid(u0)
 assert abs(float(q.mean())-model['mean_target'])<1.e-8
 grad=float(((q-p)*r['h']).mean())
 check=next(x for x in csv.DictReader((V/'receiver/diagnostic.csv').open())if x['scene']==s)
 assert abs(grad-float(check['grad']))<1.e-9,(s,grad,check['grad'])
 assert sha(cpu(e.token))==e.lock['token']
 delta=t.segment_reduce((r['lag']>0).double(),'sum',lengths=r['count'],unsafe=True)
 excl='lag emission row contacts exposure match valid reliability'.split()
 out={k:cpu(val)for k,val in r.items()if k not in excl}
 out.update(q0=cpu(q0),q=cpu(q),p=cpu(p),u=cpu(u0),u0=cpu(base),history=cpu(delta),latent=cpu(latent))
 dest=T/'work/events';dest.mkdir(exist_ok=True)
 np.savez(dest/f'{s}.npz',**out)
 return len(p),grad
if __name__=='__main__':
 t.set_num_threads(1)
 t.cuda.set_per_process_memory_fraction(2910*2**20/t.cuda.get_device_properties(0).total_memory)
 t.backends.cuda.matmul.allow_tf32=False
 for s in sys.argv[1:]or all_scenes:
  n,g=sample(s);print(s,n,g,t.cuda.max_memory_reserved()//2**20,flush=True);t.cuda.empty_cache()

