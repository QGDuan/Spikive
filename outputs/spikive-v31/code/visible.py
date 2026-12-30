"""Read only the address validity of the frozen unmasked encoder. No classes or masks."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import numpy as np,json,hashlib
T=Path(__file__).resolve().parents[1];O=T.parent;Q=O/'gsn-v35'
sha=lambda x:hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
for f in sorted((Q/'current').iterdir()):
 s=f.name
 if not f.is_dir()or not(f/'sam2.json').exists():continue
 if s.startswith('d_'):
  with np.load(f'{_sp_data}/gsn-v35/free/extra/{s}.npz')as r:
   grid=r['obs'];meta=json.loads((Q/f'free/metrics/extraGeometry/{s}.json').read_bytes())
   assert sha(grid)==meta['physicalGrid']
   cnt=(grid>=0).sum(1)
 else:
  with np.load(O/f'gsn-v26/raw/optics/map/{s}_sam2.npz')as r:cnt=(r['peak']>0).sum(0)
 n=json.loads((f/'sam2.json').read_bytes())['n']
 assert len(cnt)==n and 0<=cnt.min()<=cnt.max()<=15
 count=cnt.astype('u1');count.tofile(T/f'raypick/{s}.u8')
 print(s,n,(cnt==0).sum(),round(float(cnt.mean()),3),sha(count))

