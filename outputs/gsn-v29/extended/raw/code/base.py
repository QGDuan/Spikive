import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[5]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,time,hashlib,json,os,sys
import numpy as np
D=Path(__file__).resolve().parents[1];R=D.parent;O=R.parents[1]
ROOT=Path((_sp_data + '/gsn-v26/sam2'))
GROUPS={'DTU':'dtu_15 dtu_23 dtu_24 scan105 scan24 scan63 scan69 scan97'.split(),
        'TT':'Barn Catepillar Horse Playground Train Truck'.split(),'Mip-NeRF 360':'bicycle bonsai garden kitchen room stump'.split()}
GROUP={'d_'+s:g for g,names in GROUPS.items()for s in names}
SCENES=sorted(GROUP);TAGS=[(s,'sam2')for s in SCENES]
def folder(s):
 assert s in SCENES
 return ROOT/s[2:]
def read(p):return json.loads(Path(p).read_text())
PLAN={s:read(folder(s)/'camera.json')for s in SCENES}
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
 assert t=='sam2'
 p=folder(s)/'sam2.ply';m=read(p.with_suffix('.json'))
 assert (s,t)==('d_'+m['scene'],m['teacher'])
 return np.memmap(p,dtype='<f4',mode='r',offset=m['header'],shape=(m['n'],110))[:,:3].copy()

