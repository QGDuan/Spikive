"""No target or class information is consumed by the decoder. All IDs are physical row numbers."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import os,sys,time,json,hashlib,csv,subprocess,base64
import numpy as np
HERE=Path(__file__).resolve().parent;O=HERE.parents[1];V=O/'gsn-v34';J=O/'gsn-v33/judge'
X=V/'paired';S=Path((_sp_data + '/gsn-v35'));K=S/'coverage';T=S/'pairedCover';MET=HERE/'metrics'
names={'Horse':'horse','scan97':'scan97','Truck':'truck','bonsai':'bonsai','dtu_24':'scan24','room':'room','garden':'garden'}
def read(p):return json.loads(p.read_bytes())
def sha(x):return hashlib.sha256(x if isinstance(x,bytes)else np.ascontiguousarray(x)).hexdigest()
def hd(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for t in iter(lambda:f.read(2**20),b''):h.update(t)
 return h.hexdigest()
def save(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);f=p.with_suffix(p.suffix+'.partial')
 f.write_text(json.dumps(v,indent=1,ensure_ascii=False,allow_nan=False)+'\n');f.replace(p)
def rows(p):
 with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def writecsv(p,records):
 p.parent.mkdir(exist_ok=True,parents=True);f=p.with_suffix('.part')
 with f.open('w',encoding='utf-8-sig')as stream:
  w=csv.DictWriter(stream,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 f.replace(p)
def savez(p,**items):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.part')
 with t.open('wb')as f:np.savez_compressed(f,**items)
 t.replace(p)
def node(*p,input=None):return json.loads(subprocess.check_output(['node',*p],input=None if input is None else json.dumps(input).encode()))
def data(p):
 j=read(p/'sam2.json');f=p/'sam2.ply';n=j['n']
 assert j['teacher']=='sam2'and j['header']+440*n==f.stat().st_size and hd(f)==j['ply_sha']
 a=np.memmap(f,mode='r',dtype='<f4',offset=j['header'],shape=(n,110))
 assert sha(a[:,:61])==j['geometry_sha']and sha(a[:,61:93])==j['feature_sha']
 return j,a
def get(s):return {int(k):v for k,v in read(X/f'cameras/{s}.json').items()}
def fixed():
 rows0=rows(V/'metrics/matched_transfers.csv');rows0=[r for r in rows0 if r['method']=='W14']
 assert len(rows0)==134 and len(set((r['scene'],r['q'])for r in rows0))==59
 assert all(r['source_34']=='0'and r['registered_34']=='True' and r['target_inside_34']=='1' and r['extension_33']==r['extension_34'] for r in rows0)
 return rows0
def selected(s):
 q=read(HERE/f'inputs/{s}.json')
 assert hd(HERE/f'inputs/{s}.json')==read(HERE/'cohort.json')['input_sha'][s]
 return q
