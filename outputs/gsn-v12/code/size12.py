import os,sys,numpy as np,zlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from p11prep import unpack
r=Path(os.environ['R12'])/'learn'/sys.argv[1]
def est(f):
    a=np.fromfile(f,'u1').reshape(2048,2048)
    b=np.fromfile(f.with_suffix('.idx'),'<u2')
    sc=f.stem.split('_')[0]
    order,=unpack(sc+'-gs',['order'])
    def size(x):return len(zlib.compress(x.tobytes(),5))
    # order channels by their most similar coarse partition
    uniq,pos=np.unique(b[order],return_index=True);per=np.r_[0,np.setdiff1d(np.arange(1,2048),uniq),uniq[np.argsort(pos)]]
    per=per[np.sort(np.unique(per,return_index=True)[1])]
    inv=np.argsort(per).astype('u2')
    i=inv[b[order]]
    s=a[per][:,per]
    return [size(b),size(i.view('u1').reshape(-1,2).T),size(a),size(s),size(s//16),size(s//32),size((s>=128).astype('u1')),size((s//16)[np.tril_indices(len(a))])]
with ProcessPoolExecutor(max_workers=5)as pool:m=list(pool.map(est,r.glob('*.aff')))
print(np.sum(m,0))
