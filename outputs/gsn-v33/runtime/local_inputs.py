from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,time,hashlib,json,os,sys
import numpy as np
LOCAL=Path(__file__).resolve().parent;O=LOCAL.parents[1];R=O/'gsn-v29/extended';D=R/'raw'
ROOT=LOCAL/'maps'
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
inputs=read(LOCAL/'inputs.json')
assert set(PLAN)==set(inputs)
for tag,cam in PLAN.items():
 if hd(folder(tag)/'camera.json')!=inputs[tag]['camera']:raise RuntimeError('camera signature mismatch')
def xyz_of(s,t):
 assert t=='sam2'
 x=np.load(folder(s)/'xyz.npy',allow_pickle=False)
 if sha(x)!=inputs[s]['xyz']:raise RuntimeError('anchor mismatch')
 return x
