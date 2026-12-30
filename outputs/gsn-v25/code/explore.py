from paths import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from concurrent.futures import ProcessPoolExecutor
def job(pair):
 s,t=pair; x,f,_,_=inputs(s,t)
 n=len(x); g=adj(s,n); c,W,w,end=control(s,t,x,f,g)
 valid=np.linalg.norm(f,axis=1)>.5; lost=valid&(c==0)
 a=np.flatnonzero(lost)
 have=c>0
 while True:
  y=a[~have[a]]; good=have[g[y]].any(1)
  if not good.any():break
  have[y[good]]=1
 stranded=lost&~have
 folder=R/"metrics/stranded";folder.mkdir(exist_ok=True,parents=True)
 np.save(folder/f"{s}_{t}.npy",np.flatnonzero(stranded).astype("<i4"))
 i=np.repeat(np.arange(n,dtype='i4'),12); j=g.reshape(-1); ok=valid[i]&valid[j]
 e=csr_matrix((np.ones(ok.sum(),'u1'),(i[ok],j[ok])),shape=(n,n))
 k,l=connected_components(e,directed=False)
 m=np.bincount(l,minlength=k); h=np.bincount(l[c>0],minlength=k)
 isolated=stranded&(h[l]==0); which=np.flatnonzero(isolated)
 labels=np.unique(l[which])
 b,u,v,G,rho=w; eta0=b-.5*u+v+G
 return dict(scene=s,teacher=t,n=n,valid=int(valid.sum()),lost=int(len(a)),stranded=int(stranded.sum()),isolated=len(which),ncomp=len(labels),singletons=int((m[labels]==1).sum()),sizeMax=int(m[labels].max(initial=0)),no_forward_with_reverse=int((stranded&~isolated).sum()),zero_ceiling=eta0)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as pool:
  rows=list(pool.map(job,TAGS))
 write(R/'metrics/origin.json',rows)
 print({k:sum(a[k] for a in rows) for k in rows[0] if k not in ('scene','teacher','zero_ceiling','sizeMax')})
 for r in rows:print(*r.values())
