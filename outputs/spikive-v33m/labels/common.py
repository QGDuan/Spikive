import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import os,sys,json,time,csv,hashlib,cv2,numpy as np
M=Path(__file__).resolve().parent; O=M.parents[1];T=O/'spikive-v33';D=Path((_sp_data));L=D/'spikive-v33m/labels'
F=D/'gsn-v35/fit'; R=O/'gsn-v26/raw';H=O/'gsn-v34/current'
cv2.setNumThreads(1)
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):
 p=Path(p);u=p.with_suffix('.partial');u.write_text(json.dumps(x,indent=1,ensure_ascii=False,allow_nan=False)+'\n');u.replace(p)
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else np.ascontiguousarray(x)).hexdigest()
def hd(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(2**20),b''):h.update(block)
 return h.hexdigest()
def alias(s):return {'d_dtu_24':'scan24','d_room':'living','room':'living','lounge':'living'}.get(s,s.removeprefix('d_').lower())
def address(s):return F/f'eval/rays/{s}.npz' if s.startswith('d_') else R/f'optics/map/{s}_sam2.npz'
def rgb(f):return cv2.cvtColor(cv2.imread(str(f)),cv2.COLOR_BGR2RGB)
def writecsv(p,rows):
 with Path(p).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
