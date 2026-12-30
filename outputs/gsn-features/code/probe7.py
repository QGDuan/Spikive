"""Keep all V6 graph edges and camera observations. Replace only the feature path."""
from grid7 import *
import joint6 as j,eval6,gc,time
import scale5
def assign(sc,m):
 donor=np.load(TMP/f'donors/{sc}.npz');n=len(donor['donor'])
 idx=donor['donor'];xy=donor['xy'];out=None
 for i in plan[sc]['train']:
  a=np.flatnonzero(idx==i)
  z,size=image(m,sc,i)
  if out is None:out=np.zeros((n,len(z)),'f4')
  if len(a):
   assert np.all(xy[a]<size[:2][::-1])
   out[a]=F.normalize(sample(z,size,xy[a].astype('f4')),dim=1).numpy()
 assert np.isfinite(out).all() and not np.any(out[idx<0])
 return out
def rebind(z,f):
 # No label or geometry updates. Recompute all quantities that depend on f.
 assert f.dtype==np.float32 and f.flags.c_contiguous and f.shape[0]==z.n
 s=z.f;w=f.shape[1]
 if z.ptr:z.lib.close6(z.ptr);z.ptr=None
 s.f=f
 mu=f.mean(0,dtype=np.float64)
 moment=f.T@f/z.n;cov=moment-np.outer(mu,mu)
 s.background=mu;s.variance=max(1.e-6,1.-float(mu@mu))
 s.rank=float(np.clip(cov.trace()**2/max(float(np.square(cov).sum()),1.e-12),1,w))
 pooled=np.zeros((len(s.quality),w+1),'f4')
 s.native.pool5(z.p.buf,f.ctypes.data,w,pooled.ctypes.data)
 assert np.array_equal(pooled[:,-1],s.mass)
 s.sums=np.ascontiguousarray(pooled[:,:-1])
 z.lib=j.native(width=w)
 z.ptr=z.lib.open6(z.p.remote.ctypes.data,z.p.buf,z.p.model.ctypes.data,z.surface.ctypes.data,s.f.ctypes.data,z.threads)
def process(sc,methods):
 z=j.Decoder(sc,threads=3);tasks=eval6.tasks(sc);seeds=[q['seed']for q in tasks]
 # Self-test: restoring exactly the original features must restore every ordered ID.
 rebind(z,z.f.f)
 check=[x for x in read(V6/'metrics/ids6.csv')if x['method']=='observed'and x['scene']==sc]
 assert [j.digest(a) for a in z.clicks(seeds)]==[r['sha256']for r in check]
 for m in methods:
  dest=TMP/'pred'/m;dest.mkdir(exist_ok=True,parents=True)
  file=dest/f'{sc}.npz'
  if file.exists():continue
  t=time.perf_counter()
  f=assign(sc,m)
  rebind(z,f)
  elapsed=time.perf_counter()-t;t=time.perf_counter()
  out=z.clicks(seeds);duration=time.perf_counter()-t
  rows=[dict(q,method=m,seed_id=int(arr[0])if len(arr)else -1,count=len(arr),sha=j.digest(arr),width=f.shape[1],rank=z.f.rank,variance=z.f.variance)for q,arr in zip(tasks,out)]
  assert all(a['seed_id']==a['seed'] for a in rows)
  write(dest/f'{sc}.csv',rows)
  with file.with_suffix('.tmp').open('wb')as stream:np.savez(stream,ids=np.concatenate(out),offsets=np.r_[0,np.cumsum([len(a) for a in out])])
  file.with_suffix('.tmp').replace(file)
  print(sc,m,f.shape,round(elapsed,2),round(duration,2),round(z.f.rank,3),sum(map(len,out)),flush=True)
  del f;gc.collect()
def combine(names,tag):
 dst=TMP/tag;dst.mkdir(exist_ok=True,parents=True);rows=[]
 for sc in plan:
  packed={}
  for m in names:
   d=TMP/'pred'/m
   with np.load(d/f'{sc}.npz')as v:
    packed.update({f'{m}__{k}':u for k,u in v.items()})
   rows+=read(d/f'{sc}.csv')
  np.savez(dst/f'{sc}.npz',**packed)
 assert len(rows)==402*len(names)
 write(ROOT/f'metrics/ids_{tag}.csv',rows)
if __name__=='__main__':
 torch.set_num_threads(3)
 tag=sys.argv[1];ms=sum([variants(name) for name in sys.argv[2:]],[])
 for s in plan:process(s,ms)
 combine(ms,tag)
