"""Make reversible cache checkpoints for the independent objective only; no scene assets are modified."""
from pathlib import Path
import hashlib,numpy as np,os
T=Path(__file__).resolve().parent
cache=T/'work/traces'
required='angles angles_y near near_y local_y y cs_y syn syn_y src src_y both wrep wrep_y kernel num vis debt delay debt_y delay_y observed x c z cross surface launch age clock probe_seed'.split()
original=0;compact=0
for p in sorted(cache.glob('*.npz')):
    with np.load(p)as z:
        if '_double' in z.files:continue
        a={k:z[k]for k in required}
        floating=[k for k,x in a.items()if x.dtype==np.float64 and np.all(x==x.astype('f4'))]
        rep={k:(x.astype('f4')if k in floating else x)for k,x in a.items()}
    tmp=p.with_suffix('.part')
    with tmp.open('xb')as h:np.savez_compressed(h,**rep,_double=np.array(floating))
    with np.load(tmp)as f:
        assert all(np.array_equal(a[k],f[k].astype(a[k].dtype))for k in a)
    original+=p.stat().st_size;compact+=tmp.stat().st_size
    os.replace(tmp,p)
print(original,compact)

