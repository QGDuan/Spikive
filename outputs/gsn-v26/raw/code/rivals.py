from base import *
from scipy.spatial import cKDTree
def build(pair):
 s,t=pair;name=s+'_'+t
 xyz=xyz_of(s,t);n=len(xyz)
 rng=np.random.default_rng(260713)
 other=np.empty((n,5),'i4')
 # Stimuli are sampled uniformly from the five nearest distinct points
 # of a spatially subsampled cloud. No descriptors are involved.
 for j,step in enumerate([1,8,64,512,4096]):
  pop=rng.choice(n,max(8,n//step),replace=False)
  v=pop[cKDTree(xyz[pop]).query(xyz,k=5,workers=1)[1]]
  key=rng.random(v.shape)+(v==np.arange(n)[:,None])
  other[:,j]=v[np.arange(n),key.argmin(1)]
 assert (other!=np.arange(n)[:,None]).all()
 np.save(D/f'graph/{name}_rivals.npy',other)
 print(name,flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(7)as p:list(p.map(build,TAGS))
