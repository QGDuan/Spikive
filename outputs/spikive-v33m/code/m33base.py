"""Read-only V33 source and a separate experimental tree. Do not inject labels into inference."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import sys,os,json,hashlib
M=Path(__file__).resolve().parents[1]
SRC=M.parent/'spikive-v33'
DATA=Path((_sp_data + '/spikive-v33m'))
def file_sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
    for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def dump(p,rec):
 p.parent.mkdir(exist_ok=True,parents=True)
 buf=json.dumps(rec,ensure_ascii=False,indent=1,allow_nan=False).encode()
 temp=p.with_suffix('.tmp')
 temp.write_bytes(buf)
 temp.replace(p)
def guard_train(event,args):
 if event!='open' or not isinstance(args[0],str):return
 a=str(Path(args[0]).absolute()).lower()
 if any(w in a for w in ('/judge/','/timejudge/','/predictions/','/references/','/reference_lock','/new-seeds.json','/masked-main/','/gsn-v14/','/multi-main','/masked-extra/','/supplement/retrospective','/clock/blind/')):
    raise PermissionError(a)
def guard_decode(event,args):
 if event!='open' or not isinstance(args[0],str):return
 pth=str(Path(args[0]).absolute()).lower()
 if any(w in pth for w in ('/labels/','/references/','/references.csv','/images.csv','/objects.json','/gsn-v14/','/masked-main/','/tasks/','/supplement/data/','/masks/','/metrics/atlas/','/timejudge/','/judge/')) and not pth.endswith('/new-seeds.json'):raise PermissionError(pth)
def baseline(scene):
 p=SRC/f'learn/models/{scene}.json'
 assert file_sha(p)==LOCK['archive'][scene]
 return json.loads(p.read_bytes())
LOCK=json.loads((SRC/'lock.json').read_text())
for rel,dig in LOCK['code'].items():assert file_sha(SRC/rel)==dig,rel
SC=sorted(LOCK['archive'])
sys.path.insert(0,str(SRC/'code'))
