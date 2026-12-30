import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
from pathlib import Path
import time,hashlib,json,os,sys
import numpy as np
N=Path(__file__).resolve().parents[1]; A=N.parent/'gsn-v32'; Z=N.parent/'gsn-v29';U=Z/'upgrade'
G=Path(_sp_project)
B=Path((_sp_data + '/gsn-v33'))
D=B.parent/'gsn-v26/sam2'
order='Truck Horse bonsai garden Train Barn Playground Catepillar kitchen bicycle room stump'.split()
def read(p):return json.loads(p.read_bytes())
def write(p,d):
 p.parent.mkdir(exist_ok=True,parents=True); t=p.with_suffix('.part'); t.write_text(json.dumps(d,indent=1,ensure_ascii=False,allow_nan=False)+'\n'); t.replace(p)
def sha(a):return hashlib.sha256(a if isinstance(a,bytes) else np.ascontiguousarray(a)).hexdigest()
def ply(path):
 p=path/'sam2.ply';info=read(p.with_suffix('.json'));n=info['n'];assert p.stat().st_size==info['header']+440*n
 return np.memmap(p,mode='r',dtype='<f4',offset=info['header'],shape=(n,110))
def save(name,s,j,n):
 assert j.min()>=0 and j.max()<n
 d=N/'variants'/name/s;d.mkdir(exist_ok=True,parents=True)
 tmp=d/'parent.part';j.astype('<i4').tofile(tmp);tmp.replace(d/'parent.i32')
if __name__=='__main__':
 from scipy.spatial import cKDTree
 for s in order:
  d=A/'accurate'/s;x=ply(d);o=ply(D/s);n=len(o)
  assert sha(o[:,:3])==read(U/'long'/s/'sam2.json')['xyz_sha']
  p=np.fromfile(d/'parent.i32','<i4');b=np.fromfile(d/'birth.u8','u1')
  assert np.array_equal(p[:n],np.arange(n))
  j=p.copy();j[n:]=cKDTree(o[:,:3]).query(x[n:,:3],workers=6)[1]
  print(s,n,len(p),np.mean(p!=j),np.bincount(b[p!=j]),flush=True)
  save('final_xyz',s,j,n)
