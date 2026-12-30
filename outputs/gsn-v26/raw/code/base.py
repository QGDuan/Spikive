"""Only raw geometry and raw independently encoded native features can be used."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,time,hashlib,json,os,sys
import numpy as np
D=Path(__file__).resolve().parents[1];R=D.parent;O=R.parent
PLAN=json.loads((O/'gsn-features/plan.json').read_text())
SCENES='horse truck garden bonsai room lounge scan24 scan97'.split()
TEACHERS=['sam1','sam2','dinov3','radio']
TAGS=[(s,t)for t in TEACHERS for s in SCENES]
ARMS=['FlatSH','Instant','RawWB','RawLeak']
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.part')
 tmp.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=1)+'\n');tmp.replace(p)
def sha(x):return hashlib.sha256(x if isinstance(x,bytes)else np.ascontiguousarray(x)).hexdigest()
def hd(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def xyz_of(s,t):
 # No previous projected descriptor, ID, address, mask, direction or state.
 p=O/f'gsn-v14/ply/{s}/{t}.ply';m=read(p.with_suffix('.json'))
 assert (s,t)==(m['scene'],m['teacher'])
 return np.memmap(p,dtype='<f4',mode='r',offset=m['header'],shape=(m['n'],110))[:,:3].copy()
