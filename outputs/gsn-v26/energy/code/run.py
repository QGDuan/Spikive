"""Standalone ctypes runtime. No torch, label sources, image data or historical segmentation modules."""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[2]/'raw/code'))
from direct import *
Y=R/'energy'
ARMS=['Energy','ScaleVote']
import ctypes as C
p=C.c_void_p;i=C.c_int
lib=C.CDLL(str(Y/'work/step.so'))
lib.create.argtypes=[i,i,i]+[p]*8;lib.create.restype=p
lib.drop.argtypes=[p];lib.drop.restype=None
lib.query.argtypes=[p,i,i,p,p,p,p];lib.query.restype=None
def ptr(x):return x.ctypes.data
def loaded(s,t):
 start=time.perf_counter();tag=s+'_'+t
 raw,obs,flags,best,h=rows(s,t);chosen=best(32767)
 with np.load(D/f'graph/{tag}.npz')as z:g=z['g']
 a=[raw,obs,flags,chosen,g]
 assert raw.shape[1]%32==0 and all(x.flags.c_contiguous for x in a) and len(obs)==len(g)
 assert all(x.dtype==np.int32 for x in a[1:]) and ((chosen>=0)==(flags>0)).all()
 return tag,a,h,(time.perf_counter()-start)*1000
class Field:
 def __init__(self,record,method):
  tag,base,h,loadms=record;start=time.perf_counter()
  root=D/('models'if method=='FlatSH'else'learned')
  rec=read(root/f'{tag}.json');raw,obs,flags,chosen,g=base;self.n=n=len(g)
  assert rec['tokens']==h and rec['lookup']==sha(obs) and rec['graph']==sha(g) and rec['n']==n
  assert method in ARMS
  a='RawLeak'
  w='RawLeak'if a=='Instant'else a
  with np.load(root/f'{tag}.npz')as z:
   syn,opp=z[w],z['opposition']
  assert sha(syn)==rec['sha'][w] and sha(opp)==rec['sha']['opposition']
  assert syn.shape==(n,16) and syn.dtype==np.float32 and opp.dtype==np.float32 and opp.shape==(n,)
  assert np.isfinite(syn).all()and syn.min()>=0 and syn.max()<1.00001 and np.isfinite(opp).all()
  par=np.array(rec['methods'][a]['weights'],dtype=np.float64)
  assert 0<=par[6]<=1 and par[3]>=0 and par.shape==(9,) and np.isfinite(par).all()
  values=np.load(Y/f'models/{tag}.npy')
  assert values.shape==(n,5) and values.dtype==np.float32
  if method=='Energy':
   # E(1+E_raw) followed by log, in place of E(log(1+E_raw)).
   valid=values>=0;count=valid.sum(1)
   r=np.expm1(np.where(valid,values.astype('f8'),0.)).sum(1)
   opp=np.log1p(r/np.maximum(1,count)).astype('f4')
   assert np.isfinite(opp).all()
   opp=np.broadcast_to(opp[:,None],(n,5)).copy()
  else:opp=values
  self.refs=base+[syn,opp,par];self.par=par.tolist()
  self.ids=np.empty(n,'i4');self.bits=np.empty((n+7)//8,'u1');self.stats=np.empty(9,'i4');self.timer=np.empty(1,'f8')
  self.net=lib.create(n,raw.shape[1],len(raw),*map(ptr,self.refs));assert self.net
  self.build_ms=(time.perf_counter()-start)*1000
 def close(self):
  if self.net:lib.drop(self.net);self.net=None
 def click(self,seed,bound=True,diagnostics=True):
  assert self.net and -1<=seed<self.n
  lib.query(self.net,int(seed),int(bound),ptr(self.ids),ptr(self.bits) if diagnostics else None,ptr(self.stats),ptr(self.timer))
  n,same,cross,num,events,block,waves,limit,positive=map(int,self.stats)
  assert 0<=n==same+cross+(seed>=0)<=num<=self.n
  out=dict(seed=int(seed),n=n,same=same,cross=cross,touched=num,events=events,stop=block,waves=waves,ceiling=limit,positive=positive,ms=float(self.timer[0]))
  if diagnostics:out.update(ids=self.ids[:n].copy(),touch=self.bits.copy())
  return out
def rawquery(scene,teacher,seeds,method):
 net=Field(loaded(scene,teacher),method)
 try:return [net.click(int(seed))for seed in seeds]
 finally:net.close()
def run(pair,smoke=False):
 s,t=pair;rec=loaded(s,t);tag,base,_,loadms=rec;n=len(base[1])
 if smoke:
  seeds=np.random.default_rng(27226).choice(np.flatnonzero(base[2]>0),5,replace=False).tolist()
 else:
  qs=sorted([r for r in csv.DictReader((R/'judge/seeds.csv').open(encoding='utf-8-sig'))if(r['scene'],r['teacher'])==pair],key=lambda r:int(r['q']))
  assert [int(r['q'])for r in qs]==list(range(len(qs))) and qs
  seeds=[int(r['seed'])for r in qs]
 for arm in ARMS:
  net=Field(rec,arm)
  out=[];ids=[];touch=[];fired=[]
  for seed in seeds:
   a=net.click(seed);y=a.pop('ids');bit=a.pop('touch')
   assert np.all(np.unpackbits(bit,count=n)[y]==1)and len(np.unique(y))==len(y)
   assert np.unpackbits(bit).sum()==a['touched']
   b=net.click(seed,False)
   for key in ['same','cross','waves','touched']:assert a[key]==b[key]
   assert np.array_equal(y,b['ids'])and np.array_equal(bit,b['touch'])
   if arm in ('Instant','RawWB'):assert a['cross']==0
   active=np.zeros(n,'u1');active[y]=1;fired.append(np.packbits(active));touch.append(bit);ids.append(y)
   out.append(dict(a,ids=sha(y)))
  data=dict(tag=tag,arm=arm,seeds=seeds,n=n,load_ms=loadms,build_ms=net.build_ms,par=net.par,out=out)
  net.close()
  if smoke:save(Y/f'metrics/smoke/{tag}_{arm}.json',data)
  else:
   path=Y/f'predictions/{tag}_{arm}.npz'
   assert not path.exists()
   np.savez_compressed(path,ids=np.concatenate(ids),offsets=np.cumsum([0]+list(map(len,ids))),seeds=np.array(seeds,'i4'),
    ms=np.array([a['ms']for a in out]),same=np.array([a['same']for a in out]),cross=np.array([a['cross']for a in out]),
    terminal=np.zeros(len(out),'i4'),touched_bits=np.stack(touch),fired_bits=np.stack(fired))
   save(Y/f'events/{tag}_{arm}.json',dict(data,prediction_sha=hd(path)))
  print(tag,arm,[len(y)for y in ids] if smoke else sum(map(len,ids)),round(sum(a['ms']for a in out),1),flush=True)
def smokeone(pair):run(pair,True)
if __name__=='__main__':
 if '--smoke'in sys.argv:
  with ProcessPoolExecutor(6)as p:list(p.map(smokeone,TAGS))
 else:
  from seal import verify
  verify()
  with ProcessPoolExecutor(6)as p:list(p.map(run,TAGS))
