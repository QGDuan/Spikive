"""Residual quantization and coordinate refinement. No supervision or task labels."""
from w10base import *
def assign(a,centers):
 key=(-.5*(centers*centers).sum(1)).astype('f4')
 out=np.empty(len(a),'u1')
 for j in range(0,len(a),4096):
  z=a[j:j+4096]@centers.T
  z+=key
  out[j:j+len(z)]=z.argmax(1)
 return out
def learn(a,centers):
 ids=assign(a,centers);count=np.bincount(ids,minlength=256).clip(1)
 for j in range(a.shape[1]):
  centers[:,j]=np.bincount(ids,weights=a[:,j],minlength=256)/count
 centers[0]=0
 return centers
def quantize(f,levels=11,train=16000,rounds=8,refine=1):
 rg=np.random.default_rng(328)
 alive=np.any(f!=0,1);res=f.copy()
 ix=rg.choice(np.flatnonzero(alive),min(train,np.count_nonzero(alive)),replace=False)
 books=np.empty((levels,256,f.shape[1]),'f4');codes=np.empty((levels,len(f)),'u1')
 for i in range(levels):
  x=res[ix]
  cb=x[rg.choice(len(x),256,replace=False)].copy();cb[0]=0
  for e in range(rounds):learn(x,cb)
  cb=cb.astype('f2').astype('f4')
  ids=assign(res,cb)
  assert not np.any(ids[~alive])
  books[i]=cb;codes[i]=ids;res-=cb[ids]
 # Re-optimize the code at each level against the reconstruction from all other levels.
 # No codebook updates in this pass: each assignment cannot increase reconstruction error.
 for rep in range(refine):
  for i in range(levels):
   cb=books[i];res+=cb[codes[i]]
   codes[i]=assign(res,cb);res-=cb[codes[i]]
   assert not np.any(codes[i][~alive])
 return books.astype('f2'),codes,res
def vq(sc,t,levels=11):
 start=time.monotonic();a=order(sc)
 local=os.environ.get('W10_FIELD')=='local'
 if local:
  import r10_pack as R
  f=R.field(sc,t,len(a))
 else:
  _,ply=E.restore(sc,t);f=np.ascontiguousarray(ply[:,61:93]);del ply
  assert sha(f)==E.receipt(sc,t)['feature_sha256']
 n=len(f);mu=f.mean(0,dtype='f8');cov=f.T@f/n-np.outer(mu,mu)
 rank=np.clip(cov.trace()**2/max(float(np.square(cov).sum()),1.e-12),1,32)
 stats=np.r_[mu,max(1.e-6,1.-float(mu@mu)),rank].astype('f8')
 books,codes,res=quantize(f,levels=levels,refine=1)
 out=f-res;alive=np.any(f!=0,1);out/=np.maximum(1.e-8,np.linalg.norm(out,axis=1,keepdims=True))
 sim=np.sum(out[alive]*f[alive],axis=1)
 e=Pack();e.add('stats',stats);e.add('books',books);e.add('codes',codes[:,a])
 b=e.save(n,T/('local'if local else'vectors'),f'{sc}-{t}')
 row=dict(scene=sc,teacher=t,n=n,sha=sha(f),levels=levels,cos=float(sim.mean()),p05=float(np.percentile(sim,5)),bytes=b,secs=round(time.monotonic()-start,1))
 print(row,flush=True);return row
def one(job):return vq(*job)
if __name__=='__main__':
 fields=sys.argv[1:]or SCENES
 jobs=[(sc,t,int(os.environ.get('W10_LEVELS','11'))) for sc in fields for t in TEACHERS]
 with ProcessPoolExecutor(max_workers=int(os.environ.get('W10_JOBS','3')))as pool:rows=list(pool.map(one,jobs))
 write('w10vq_'+os.environ.get('W10_FIELD','v8'),rows);print('total',sum(r['bytes']for r in rows),flush=True)
