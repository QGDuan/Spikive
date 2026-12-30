"""Cut14 data plane. Fixed original SAM2 32D PLY, no views and no external graph."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import sys,numpy as np,json,hashlib,time,os
P=Path(__file__).resolve().parent;O=P.parents[1];H=O/'gsn-v14';R=Path((_sp_data + '/gsn-v35/minus'))
SCENES=['scan97','scan24','horse','garden','truck','room','bonsai','lounge']
for d in ['adj','synapse','tmp']:(R/d).mkdir(exist_ok=True,parents=True)
def sha(x):return hashlib.sha256(x if isinstance(x,bytes)else np.ascontiguousarray(x)).hexdigest()
def js(p):return json.loads(p.read_bytes())
def save(p,obj):
 p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def raw(s):
 assert s in SCENES
 d=H/'ply'/s;m=js(d/'sam2.json')
 assert m['teacher']=='sam2'and m['scene']==s
 n=m['n'];a=np.memmap(d/'sam2.ply','<f4','r',offset=m['header'],shape=(n,110))
 x=a[:,:3].copy();f=a[:,61:93].copy()
 assert sha(f)==m['feature_sha']and np.isfinite(f).all()and np.isfinite(x).all()
 return x,f
def sha_file(p):return sha(p.read_bytes())
def graph(s):
 x,f=raw(s);adj=np.fromfile(R/f'adj/{s}.adj','<u4').reshape(len(x),12)
 g=js(P/f'time12/{s}_sam2.json')
 assert sha(x)==g['xyz_sha']and sha(f)==g['feature_sha']and sha(adj)==g['adj_sha']
 return x,f,adj
