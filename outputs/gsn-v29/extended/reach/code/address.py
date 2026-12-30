"""Address counterfactual: feed learned log-length into the contact location, not just the gate."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'code'))
from common import *
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
def build(s):
    t0=time.perf_counter();tag=s+'_sam2'
    for wait in range(600):
        if (Z/f"context/models/{tag}_Context.json").exists():break
        time.sleep(1)
    with np.load(Z/f'context/models/{tag}_Context.npz')as r:
        field=r['field'];start=r['start'];targets=r['indices']
    x=field[:,:3].astype('f8');L=np.exp(field[:,3].astype('f8'))
    tree=cKDTree(x)
    with np.load(D/f'graph/{tag}.npz')as r:g=r['g']
    # Every ray samples the physical nearest valid location at the sender's
    # predicted half-decorrelation length. One shared recipe, no angular or size threshold.
    out=np.empty_like(g)
    for i in np.arange(len(x)).reshape(-1)[::8192]:
        j=slice(i,i+8192)
        direction=x[g[j]]-x[j,None]
        direction/=np.linalg.norm(direction,axis=2,keepdims=True).clip(1e-12)
        out[j]=tree.query(x[j,None]+L[j,None,None]*direction,workers=1)[1]
    # Ordered directed pairs, without duplicates, self loops or retransmission on an old edge.
    n=len(x)
    a=np.arange(n,dtype='i8')[:,None]*n+out
    a=np.unique(a)
    k=np.repeat(np.arange(n,dtype='i8'),np.diff(start))*n+targets
    a=a[(a//n!=a%n)&(k[np.searchsorted(k,a).clip(0,len(k)-1)]!=a)]
    src=(a//n).astype('i4');dest=(a%n).astype('i4')
    np.savez(Z/f'reach/work/{s}.npz',src=src,dest=dest)
    stats=dict(n=n,new=len(src),coverage=int(np.unique(dest).size),sha_src=sha(src),sha_dst=sha(dest),time_s=time.perf_counter()-t0)
    print(s,stats['new'],stats['coverage'],round(stats['time_s'],2),flush=True)
    return stats
if __name__=='__main__':
 with ProcessPoolExecutor(6)as p:save(Z/'reach/addresses.json',{s:r for s,r in zip(SCENES,p.map(build,SCENES))})
