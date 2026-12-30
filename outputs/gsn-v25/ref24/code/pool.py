"""3D-only adaptation of self12_train/pool. No camera, DC, scene label or 2D input."""
from paths import *
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct,scipy.sparse as sp,time
tree=ct.CDLL(str(R/'work/tree.so'))
tree.make_tree.argtypes=[ct.c_int]+[ct.c_void_p]*4+[ct.c_float]*4+[ct.c_int]*2
tree.micro.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_float,ct.c_void_p]
def sq(a,b):
 d=a-b;return np.einsum('...j,...j->...',d,d)
def dot(a,b):return np.einsum('...j,...j->...',a,b)
def pool(pair):
 t0=time.monotonic();s,t=pair
 x,f,_,meta=inputs(s,t);n=len(x);g=adj(s,n)
 valid=dot(f,f)>.5;ids=np.flatnonzero(valid)
 assert len(ids)>65536
 da,df=np.empty((2,n,12),'f4')
 for start in range(0,n,16384):
  j=slice(start,start+16384)
  da[j]=sq(x[j,None],x[g[j]]);df[j]=sq(f[j,None],f[g[j]])
 r=np.sqrt(np.maximum(da[:,6],1e-15))
 sep=np.median(sq(f[ids],f[np.random.default_rng(889).permutation(ids)]))
 scale=max(1e-12,np.sqrt(sep*np.median(df[ids,6])))
 w=np.exp(-np.minimum(.5*(da/(r[:,None]*r[g]+1.e-14)+3.*df/scale),18.))
 w[~valid]=0;w[~valid[g]]=0
 # Existing mutual-best agglomeration ABI has three extra channels. They are zero throughout.
 values=np.zeros((n,35),'f4');values[:,:32]=f
 out=np.zeros((2*n,10),'f4')
 assert w.dtype==np.float32 and w.flags.c_contiguous and g.flags.c_contiguous
 z=tree.make_tree(n,values.ctypes.data,g.ctypes.data,w.ctypes.data,out.ctypes.data,0.,10./max(sep,1e-12),.6,1.,0,12)
 assert n<=z<2*n
 code=np.zeros(n,'i4')
 size=tree.micro(n,z-n,out[n:].ctypes.data,64.,code.ctypes.data)
 assert size==1+code.max()
 mass=np.bincount(code[ids],minlength=size)
 keep=np.argsort(-mass,kind='stable')[:min(n//32,8191)]
 keep=keep[mass[keep]>0];assert len(keep)>2047
 key=np.zeros(size,'i4');key[keep]=np.arange(1,len(keep)+1)
 a=key[code];a[~valid]=0
 # Only local contacts may recruit an unassigned point into a compressed cell.
 for _ in range(5):
  left=np.flatnonzero((a==0)&valid)
  if not len(left):break
  best=np.zeros(len(left),'f4');win=np.zeros(len(left),'i4')
  for k in range(12):
   j=g[left,k];sim=1+dot(f[left],f[j]);use=(sim>best)&(a[j]>0)
   best[use]=sim[use];win[use]=a[j[use]]
  a[left]=win
 l=len(keep)+1
 S=sp.csr_matrix((np.ones(n,'f4'),(a,np.arange(n))),shape=(l,n))
 F=S@f;F/=np.maximum(1e-9,np.linalg.norm(F,axis=1,keepdims=True));F[0]=0
 i=np.repeat(a,12);j=a[g.ravel()];ok=(i>0)&(j>0)&(i!=j)
 A=sp.csr_matrix((np.ones(ok.sum(),'f4'),(i[ok],j[ok])),shape=(l,l));A=(A+A.T).tocoo()
 rng=np.random.default_rng(442)
 null=dot(f[ids],f[rng.permutation(ids)])
 near=dot(f[ids],f[g[ids,rng.integers(12,size=len(ids))]])
 hist=lambda u:np.histogram(u,256,(-1,1))[0]/len(u)
 T=(np.argmax(np.cumsum(hist(null)-hist(near)))+1)/128-1
 dest=R/'work'/f'{s}_{t}.npz'
 tmp=dest.with_suffix('.part')
 with tmp.open('wb')as h:np.savez(h,code=a.astype('u2'),F=F,mass=np.bincount(a,minlength=l).astype('f4'),i=A.row,j=A.col,v=A.data,T=float(T),feature=sha(f),xyz=sha(x),adj=sha(g))
 tmp.replace(dest)
 print(s,t,n,l,len(A.data),T,round(time.monotonic()-t0,2),flush=True)
 return dict(scene=s,teacher=t,n=n,observed=int(valid.sum()),assigned=int((a>0).sum()),cells=l-1,scale=float(scale),null=float(sep),T=float(T),sec=time.monotonic()-t0)
if __name__=='__main__':
 with ProcessPoolExecutor(4)as p:write(R/'metrics/pool.json',list(p.map(pool,TAGS)))
