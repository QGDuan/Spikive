"""A shared spiking receiver. No per-instance constants or 2D correction."""
import os,sys,hashlib,ctypes as ct,subprocess,functools,tempfile,threading,zipfile,json
from pathlib import Path
import numpy as np
from scalebatch import load_aligned,ScaleBatch5
from scalebatch_posterior import posterior
from stage5 import OUT,SCENES
HERE=Path(__file__).resolve().parents[1]
TMP=Path(os.getenv('GSN6_TMP','/dev/shm/gsn6'))
D=24;H=16
ARMS=('v5','base','surface','boundary','joint')
def digest(data):return hashlib.sha256(data).hexdigest()
@functools.lru_cache(None)
def native(next_view=False,width=32):
 with tempfile.TemporaryDirectory() as td:
  tmp=td+'/pulse.so'
  subprocess.run(['g++',f'-DFEATURE_WIDTH={int(width)}',*(['-DGSN6_NEXT'] if next_view else []),'-O3','-std=c++17','-march=native','-fno-strict-aliasing','-fopenmp','-fPIC','-shared',str(HERE/'code/pulse6.cpp'),'-o',tmp],check=True)
  lib=ct.CDLL(tmp)
  P,I=ct.c_void_p,ct.c_int
  lib.open6.argtypes=[P,ct.c_char_p,P,P,P,I];lib.open6.restype=P
  lib.infer6.argtypes=[P,P,I,P,P,P,I,P,P,I,P]
  lib.probes6.argtypes=[P,P,I,P,P,I,I,I,P,P]
  lib.close6.argtypes=[P]
  for f in [lib.infer6,lib.probes6,lib.close6]:f.restype=None
  return lib

def pack_surface(sc):
 # Bounded, monotone response. One unit of integrated opacity is one pixel.
 with np.load(TMP/'surface'/f'{sc}.npz') as data:
  a=data['sum'];q=data['quality'];peak=data['max']
  assert np.isfinite(a).all() and (a>=0).all() and np.isfinite(q).all() and np.isfinite(peak).all()
  # Probability-like support for a visible footprint plus its peak and fidelity.
  u=np.sqrt((-np.expm1(-a))*peak.clip(0,1))*q.clip(0,1)
  code=np.ascontiguousarray(np.rint(u.T*255),dtype='u1')
  info=dict(n=len(code),views=data['views'].tolist(),surface=digest(code),scene=sc)
 with zipfile.ZipFile(OUT/'checkpoints/relief'/f'{sc}.zip')as z:
  meta=json.loads(z.read('samples/5500/meta.json'))
  assert meta['token_views']==info['views'] and not set(info['views'])&set(meta['eval_views'])
  info['semantics']=meta['feature_sha256']
  info['archive']=digest(z.read('sha256.json'))
 np.savez_compressed(HERE/'models'/f'surface_{sc}.npz',surface=code)
 (HERE/f'models/surface_{sc}.json').write_text(json.dumps(info,indent=2))

class Decoder:
 def __init__(self,scene,threads=4,training=False,next_view=False):
  assert scene in SCENES and 1<=threads<=16
  self.lib=native(next_view)
  self.sc=scene
  self.lock=threading.Lock()
  self.p,self.f=load_aligned(scene,archive=True,arm='relief',gate='shared')
  self.n=n=self.p.n
  self.threads=threads
  self.base=None;self.trace=[]
  src=HERE/f'models/surface_{scene}'
  with np.load(src.with_suffix('.npz'))as data:self.surface=data['surface']
  meta=json.loads(src.with_suffix('.json').read_text())
  with zipfile.ZipFile(OUT/'checkpoints/relief'/f'{scene}.zip')as z:
   assert digest(z.read('sha256.json'))==meta['archive']
  assert self.f.k==15 and self.surface.shape==(n,15)and digest(self.surface)==meta['surface']
  self.params={}
  if not training:
   for m in ARMS[1:]:
    self.params[m]=np.fromfile(HERE/f'models/{m}.bin','<f4')
    assert self.params[m].size==(D+2)*H+1 and np.isfinite(self.params[m]).all()
  self.ptr=self.lib.open6(self.p.remote.ctypes.data,self.p.buf,self.p.model.ctypes.data,self.surface.ctypes.data,self.f.f.ctypes.data,threads)
  self.out=np.empty((threads,n),np.int32)
  self.counts=np.empty((threads,n+1,2),np.uint32)
 def __del__(self):
  if getattr(self,'ptr',None):self.lib.close6(self.ptr)
 def prompts(self,seeds):
  label,att,_=posterior(self.f,np.maximum(seeds,0))
  return np.ascontiguousarray(label,'u4'),np.ascontiguousarray(att,'f4')
 def clicks(self,seeds,method='observed',threads=None,*,mode=0):
  if method=='observed':method='joint';mode=1
  prior=None
  if mode in (4,5):prior=self.clicks(seeds,'v5',threads)
  with self.lock:
   t=self.threads if threads is None else threads
   if method not in ARMS or not 1<=t<=self.threads:raise ValueError('invalid method or thread count')
   ids=np.asarray(seeds)
   if not ids.size:return []
   if ids.ndim!=1 or ids.dtype.kind not in 'iu' or ids.min()<-1 or ids.max()>=self.n:raise ValueError('bad seed')
   if method=='v5':
    if self.base is None:self.base=ScaleBatch5(self.p,self.f,threads=self.threads)
    self.trace=[]
    return self.base.clicks(seeds,threads=t)
   self.trace=[];out=[]
   for j in range(0,len(ids),self.threads):
    q=np.ascontiguousarray(ids[j:j+self.threads],'i4')
    l,a=self.prompts(q)
    ptr=None
    if prior is not None:
     pv=np.zeros((len(q),self.n),'u1')
     for k in range(len(q)):pv[k,prior[j+k]]=1
     ptr=pv.ctypes.data
    self.lib.infer6(self.ptr,q.ctypes.data,len(q),l.ctypes.data,a.ctypes.data,self.params[method].ctypes.data,min(len(q),t),self.out.ctypes.data,self.counts.ctypes.data,mode,ptr)
    for k in range(len(q)):
     waves,n=self.counts[k,0]
     out.append(self.out[k,:n].copy())
     self.trace.append(self.counts[k,1:1+int(waves)].copy())
   return out

def probe(sc,next_view=False,dest=TMP,decoder=None):
 if decoder is None:
  if not next_view:pack_surface(sc)
  d=Decoder(sc,threads=4,training=True,next_view=next_view)
 else:
  d=decoder
  assert d.sc==sc and d.threads>=4
 rg=np.random.default_rng(4326)
 f=d.f
 # Half uniform, half exposure/token balanced. Same draw rule in all eight.
 seeds=list(rg.choice(d.n,256,replace=False))
 for _ in range(256):
  v=int(rg.integers(15));k=f.winner[v]
  if _==0:bags={}
  if v not in bags:
   valid=np.flatnonzero((f.c[v]>0)&(k>0)&(f.quality[f.offset[v]+k]>0))
   ix=valid[np.argsort(k[valid])]
   bags[v]=np.split(ix,np.flatnonzero(np.diff(k[ix]))+1)
  b=bags[v];seeds.append(int(rg.choice(b[rg.integers(len(b))])))
 seeds=np.array(seeds,'i4')
 folds=np.array([sum(1<<int(k)for k in rg.choice(15,7,replace=False)) for _ in seeds],'u4')
 l,a=d.prompts(seeds)
 x=np.full((len(seeds),384,2,D),np.nan,'f4')
 d.lib.probes6(d.ptr,seeds.ctypes.data,len(seeds),l.ctypes.data,a.ctypes.data,4,8192,x.shape[1],folds.ctypes.data,x.ctypes.data)
 idx=np.where(np.isfinite(x[:,:,0,0]))
 samples=x[idx]
 assert np.isfinite(samples).all()
 np.savez(dest/f'train6_{sc}.npz',x=samples,group=idx[0],seeds=seeds,folds=folds)
 print(sc,len(samples),d.n,flush=True)
if __name__=='__main__':
 for sc in sys.argv[1:]or SCENES:probe(sc)
