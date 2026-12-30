import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
HERE=Path(__file__).resolve().parent
R=HERE.parent
O=Path(os.environ.get("SPIKIVE_ARCHIVE",(_sp_root + '/outputs')))
V=O/'gsn-v14'
PLY=V/'ply'
M=R/'models'
SCENES='scan97 room scan24 lounge bonsai garden horse truck'.split()
TEACHERS='sam1 sam2 dinov3 radio'.split()
TAGS=[(s,t) for s in SCENES for t in TEACHERS]
sys.path.insert(0,str(HERE/'upstream'))
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else np.ascontiguousarray(x)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 q=p.with_suffix('.part');q.write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False)+'\n');q.replace(p)
def inputs(s,t):
 p=PLY/s/(t+'.ply');meta=read(p.with_suffix('.json'));n=meta['n']
 assert (s,t)==(meta['scene'],meta['teacher'])
 a=np.memmap(p,mode='r',dtype='<f4',shape=(n,110),offset=meta['header'])
 x=a[:,:3].copy();f=a[:,61:93].copy()
 assert sha(f)==meta['feature_sha'] and np.isfinite(x).all() and np.isfinite(f).all()
 return x,f,a[:,54:61],meta
def adj(s,n):
 g=np.fromfile(M/'adj'/f'{s}.adj','<u4').reshape(n,12)
 assert g.max()<n and not (g==np.arange(n)[:,None]).any()
 return g
