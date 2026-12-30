"""Controlled geometric arcs intervention on W14; all other evidence and visual vectors identical."""
from common35 import *
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
assert K.name=='stride'
f=B35/'coverage'
for name in ['heat','tmp','ready','models/time12','models/end14','eval','learn','stages','gsn-v11']:(K/name).mkdir(exist_ok=True,parents=True)
for name in ['gsn-features','rgb','input','stim','eval/rays','heat/tree.so','ply','native','spatial','gsn-v11/ply']:
    if not (K/name).exists():(K/name).symlink_to(f/name)
def run(s):
    meta=js(K/f'ply/{s}/sam2.json')
    xyz=np.memmap(K/f'ply/{s}/sam2.ply',mode='r',offset=meta['header'],dtype='<f4',shape=(meta['n'],110))[:,:3].copy()
    n=len(xyz)
    g=np.empty((n,12),'<u4')
    tree=cKDTree(xyz)
    for i in np.array_split(np.arange(n),n//16384+1):
        z=tree.query(xyz[i],k=49,workers=1)[1]
        keep=z!=i[:,None];keep[:,-1]=keep[:,:-1].sum(1)<48
        g[i]=z[keep].reshape(len(i),48)[:,[0,1,2,3,4,5,7,11,15,23,31,47]]
    assert not(g==np.arange(n)[:,None]).any()
    file=K/f'eval/{s}.adj';g.tofile(file)
    v=np.fromfile(f/f'eval/{s}.adj','<u4').reshape(n,12)
    save(M/f'lift/{s}.json',dict(sha=digest(g),old=digest(v),same6=int((v[:,:6]==g[:,:6]).all(1).sum()),valid=n,features=meta['feature_sha']))
    save(K/f'stages/{s}-spatial.json',dict(scene=s,source=str(f/'stages'/f'{s}-spatial.json'),unchanged=True))
    print(s,n,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5)as pool:list(pool.map(run,scenes))

