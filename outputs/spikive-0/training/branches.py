"""Independent read-only comparison of the mask-free and supervised initializers. Never imported at training."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import numpy as np, hashlib, json, csv
here=Path(__file__).resolve().parent
P=here.parent
D=Path((_sp_data))
E=D/'spikive-0'
K=E/'clean'
def read(p):return json.loads(p.read_bytes())
def sha(data):return hashlib.sha256(data).hexdigest()
def verify(s):
 cfg=read(P/f'inputs/{s}.json')
 n=cfg['n'];seeds=np.asarray(cfg['anchors'])
 root=D/('gsn-v35/fit'if s.startswith('d_')else 'gsn-v34/full14')
 tok=D/'gsn-v35/free'/('extra'if s.startswith('d_')else '')/'layers'/s
 for f in (f'ply/{s}/sam2.ply',f'ply/{s}/sam2.json',f'eval/{s}.adj',f'eval/rays/{s}.npz',f'heat/{s}_sam2_A_64.npz'):
  assert (K/f).resolve(strict=True)==(root/f).resolve(strict=True)
 p=K/f'eval/rays/{s}.npz'
 assert sha(p.read_bytes())==cfg['rays']
 with np.load(p,allow_pickle=False)as x:
  views=x['views'].tolist();peak=x['peak']>0
 ok=peak[::2].any(0)&peak[1::2].any(0)
 unpaired=np.flatnonzero(~ok[seeds]).tolist()
 assert len(views)==15 and views==[v['view'] for v in cfg['cameras']]
 clean=E/'init'/s;supervised=E/'with-mask'/s
 a=read(clean/'meta.json');b=read(supervised/'meta.json')
 assert a==read(P/f'fit/clean/{s}.json') and n==a['n']==b['n']
 for name,fname,size in [('codes','codes.u16',2*n),('W','W.u8',2048**2)]:
  for p,m in ((clean,a),(supervised,b)):
   data=(p/fname).read_bytes();assert len(data)==size and sha(data)==m[name]
  assert a[name]!=b[name]
 with np.load(K/f'v12cue/{s}_sam2.npz')as z:
  assert sha(z['idx'])==a['codes']
  for j,c in enumerate(cfg['cameras']):
   layer=np.load(tok/f"V43_{c['view']}.npy",allow_pickle=False)
   assert layer.shape==(64,64,576) and np.isfinite(layer).all()
   assert sha(np.ascontiguousarray(layer))==c['hash']
   q=z[f'q{j}']
   assert q.shape==(1024,2) and (q[:,0]==1).all() and (q[:,1]>0).all() and (q[:,1]<1).all()
   assert z[str(j)].shape==(2048,1024)
 for step in ['learn/contrast','learn/assoc','learn/linked','learn/vote','heat/link24','heat/hsmall','heat/hlarge','eval/learn/srisk']:
  idx=K/f'{step}/{s}_sam2.idx'
  assert sha(idx.read_bytes())==a['codes'],(s,step)
 return dict(scene=s,n=n,verified_views=len(views),verified_steps=8,anchor_count=len(seeds),paired=int(ok[seeds].sum()),unpaired_slots=' '.join(map(str,unpaired)),maskfree_W=a['W'],maskfree_codes=a['codes'],W14_W=b['W'],W14_codes=b['codes'])
if __name__=='__main__':
 rows=[]
 for p in sorted((P/'inputs').glob('*.json')):
  x=verify(p.stem);print(x['scene'],x['verified_views'],x['paired'],flush=True)
  rows.append(x)
 assert len(rows)==28
 with (here/'branches.csv').open('w')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
