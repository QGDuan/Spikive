from base import *
from scipy.spatial import cKDTree
def run(pair):
 s,t=pair;tag=f'{s}_{t}';x=xyz_of(s,t);tic=time.monotonic();n=len(x);out=D/'graph'
 g=np.empty((n,16),'<i4')
 tree=cKDTree(x)
 # Multiradius geometric sampling only. No classification or feature changes.
 for ids in np.array_split(np.arange(n),1+n//8192):
  idx=tree.query(x[ids],k=list(range(1,14))+[25,49,97,193],workers=1)[1]
  first=idx[:,:13];drop=(first==ids[:,None]);drop[~drop.any(1),12]=True
  g[ids,:12]=first[~drop].reshape(-1,12);g[ids,12:]=idx[:,13:]
 assert (g!=np.arange(n)[:,None]).all()and g.max()<n
 # Independent anchor pairs in a subsampled geometric stencil. No feature search.
 rng=np.random.default_rng(262829)
 q=rng.choice(n,min(n,65536),replace=False)
 a=np.empty((len(q),2),'i4')
 for rows,step in zip(np.array_split(np.arange(len(q)),5),(1,8,64,512,4096)):
  ix=rng.choice(n,max(8,n//step),replace=False)
  candidate=ix[cKDTree(x[ix]).query(x[q[rows]],k=5)[1]]
  order=rng.random(candidate.shape)+(candidate==q[rows,None])
  a[rows]=np.take_along_axis(candidate,order.argsort(1)[:,:2],1)
 assert (q[:,None]!=a).all()
 np.savez(out/f'{tag}.npz',g=g,q=q.astype('i4'),a=a)
 m=dict(tag=tag,n=n,xyz=sha(x),graph=sha(g),seconds=time.monotonic()-tic)
 save(out/f'{tag}.json',m);print(tag,round(m['seconds'],2),flush=True);return m
if __name__=='__main__':
 with ProcessPoolExecutor(9)as pool:save(D/'metrics/geometry.json',list(pool.map(run,TAGS)))
