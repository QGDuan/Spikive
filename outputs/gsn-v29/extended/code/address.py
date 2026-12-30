"""Compile learned spatial length into physical addresses, independent of test rays.
0 = scale address, 3 = its reverse when absent. 1,2 retain the symmetric base graph."""
from common import *
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
import argparse
def build(params):
    scene,arm=params;before=time.perf_counter()
    tag=f'{scene}_sam2_{arm}'
    path=Z/f'local/models/{tag}'
    out=Z/f'work/contacts/{tag}.npz'
    if out.exists():
        assert out.with_suffix('.json').exists()
        return
    for wait in range(900):
        if path.with_suffix('.json').exists():break
        time.sleep(1)
    with np.load(path.with_suffix('.npz'))as f:
        field=f['field'];start=f['start'];dest=f['indices']
    x=field[:,:3].astype('f8');ell=np.exp(field[:,3].astype('f8'));n=len(x)
    with np.load(D/f'graph/{scene}_sam2.npz') as g:g=g['g']
    tree=cKDTree(x);ray=np.empty_like(g)
    for k in range(0,n,4096):
        r=slice(k,k+4096)
        unit=x[g[r]]-x[r,None]
        unit/=np.linalg.norm(unit,axis=-1,keepdims=True).clip(1e-12)
        ray[r]=tree.query(x[r,None]+ell[r,None,None]*unit,workers=1)[1]
    fwd=np.unique(np.arange(n,dtype='i8')[:,None]*n+ray)
    fwd=fwd[fwd//n!=fwd%n]
    base=np.repeat(np.arange(n,dtype='i8'),np.diff(start))*n+dest
    assert (np.diff(base)>0).all()
    def minus(a,b):return a[b[np.searchsorted(b,a).clip(0,len(b)-1)]!=a]
    fwd=minus(fwd,base)
    backward=minus(minus((fwd%n)*n+fwd//n,base),fwd)
    allkeys=np.r_[fwd,backward]
    a=(allkeys//n).astype('i4');b=(allkeys%n).astype('i4')
    mode=np.r_[np.zeros(len(fwd),'u1'),np.full(len(backward),3,'u1')]
    np.savez(out,src=a,dest=b,extension=mode)
    m=dict(tag=tag,forward=len(fwd),reverse=len(backward),time_s=time.perf_counter()-before,sha_src=sha(a),sha_dst=sha(b),sha_type=sha(mode),local=hd(path.with_suffix('.json')))
    save(out.with_suffix('.json'),m)
    print(tag,len(fwd),len(backward),round(m['time_s'],1),flush=True)
if __name__=='__main__':
    (Z/'work/contacts').mkdir(exist_ok=True)
    with ProcessPoolExecutor(5)as ex:
        list(ex.map(build,[(s,arm)for s in SCENES for arm in ['Adaptive','Static','Fixed']]))

