from pathlib import Path
import os, hashlib, json, time, sys
import numpy as np
R=Path(__file__).resolve().parents[1]; V=R/'ref24/assets'
O=Path(os.environ.get('SPIKIVE_ARCHIVE',R.parent))
PLY=O/'gsn-v14/ply'
M=R/'models'; P=V/'models'
SCENES='horse truck garden bonsai room lounge scan24 scan97'.split()
TEACHERS='sam1 sam2 dinov3 radio'.split()
TAGS=[(s,t) for s in SCENES for t in TEACHERS]
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else np.ascontiguousarray(x)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 q=p.with_suffix('.part');q.write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False)+'\n');q.replace(p)
def inputs(s,t):
 p=PLY/s/(t+'.ply');meta=read(p.with_suffix('.json'));n=meta['n']
 assert (meta['scene'],meta['teacher'])==(s,t)
 a=np.memmap(p,mode='r',dtype='<f4',shape=(n,110),offset=meta['header'])
 x=a[:,:3].copy();f=a[:,61:93].copy()
 assert sha(f)==meta['feature_sha'] and sha(a[:,:61])==meta['geometry_sha'] and np.isfinite(f).all()
 return x,f,a[:,54:61],meta
def adj(s,n):
 g=np.fromfile(P/'adj'/f'{s}.adj','<u4').reshape(n,12)
 assert g.max()<n and not (g==np.arange(n)[:,None]).any()
 return g
def control(s,t,x,f,g):
 k=f'{s}_{t}'; gate=read(P/'time12'/f'{k}.json'); end=read(P/'end14'/f'{k}.json'); meta=read(P/'links'/f'{k}.json')
 assert all((rec['scene'],rec['teacher'])==(s,t) for rec in [meta,gate,end])
 assert sha(x)==meta['xyz']==gate['xyz_sha'] and sha(f)==meta['feature']==end['feature']==gate['feature_sha']
 assert sha(g)==meta['adj']==end['adj']==gate['adj_sha']
 with np.load(P/'links'/f'{k}.npz',allow_pickle=False) as z:c=z['codes'];W=z['F24']
 assert sha(c)==meta['codes'] and sha(W)==meta['F24']
 return c,W,gate['w'],end['sphere']
