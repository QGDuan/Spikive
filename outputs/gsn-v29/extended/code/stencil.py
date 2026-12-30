"""Multiscale physical stimuli. No feature or label is accessed while wiring addresses."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
def build(s):
 x=xyz_of(s,'sam2');n=len(x);rng=np.random.default_rng(2801)
 tab=np.empty((n,5,8),'i4')
 for k,step in enumerate((1,8,64,512,4096)):
    pool=rng.choice(n,max(9,n//step),replace=False);tree=cKDTree(x[pool])
    for lo in range(0,n,8192):
        ii=np.arange(lo,min(n,lo+8192));j=pool[tree.query(x[ii],k=9,workers=1)[1]]
        # Retain closest 8 excluding the physical self, including coincident rows.
        tab[ii,k]=np.take_along_axis(j,(ii[:,None]==j).argsort(kind='stable')[:,:8],axis=1)
 assert not (tab==np.arange(n)[:,None,None]).any()
 np.save(Z/f'work/{s}.npy',tab)
 return dict(scene=s,xyz=sha(x),indices=sha(tab),shape=list(tab.shape))
if __name__=='__main__':
 with ProcessPoolExecutor(6)as pool:save(Z/'metrics/stencil.json',{s:d for s,d in zip(SCENES,pool.map(build,SCENES))})
