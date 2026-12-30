"""Freeze the decoder input contract, removing its startup dependency on removable training storage."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from base33 import *
import shutil
rt=N/'runtime';rt.mkdir(exist_ok=True)
library=Z/'extended/raw'
info={}
for tag,m in read(Z/'extended/metrics/maps.json').items():
 s=tag[2:];p=D/s;src=ply(p);dst=rt/'maps'/s;dst.mkdir(exist_ok=True,parents=True)
 xyz=src[:,:3].copy();feature=src[:,61:93].copy()
 assert sha(xyz)==read(Z/f'extended/models/{tag}_sam2_Adaptive.json')['xyz']
 assert sha(feature)==read(p/'sam2.json')['feature_sha']
 # These are historical decoder inputs, not a second optical field. No colors, radii or rotations.
 np.save(dst/'xyz.npy',xyz,allow_pickle=False)
 np.save(dst/'legacy32.npy',feature,allow_pickle=False)
 shutil.copy2(p/'camera.json',dst/'camera.json')
 assert read(dst/'camera.json')['train']==m['train']
 info[tag]=dict(n=len(src),xyz=sha(xyz),feature=sha(feature),camera=sha((dst/'camera.json').read_bytes()))
write(rt/'inputs.json',info)
p=(library/'code/base.py').read_text()
p=p.replace("D=Path(__file__).resolve().parents[1];R=D.parent;O=R.parents[1]","LOCAL=Path(__file__).resolve().parent;O=LOCAL.parents[1];R=O/'gsn-v29/extended';D=R/'raw'").replace("ROOT=Path((_sp_data + '/gsn-v26/sam2'))","ROOT=LOCAL/'maps'")
p=p.split('def xyz_of(')[0]+"""inputs=read(LOCAL/'inputs.json')
assert set(PLAN)==set(inputs)
for tag,cam in PLAN.items():
 if hd(folder(tag)/'camera.json')!=inputs[tag]['camera']:raise RuntimeError('camera signature mismatch')
def xyz_of(s,t):
 assert t=='sam2'
 x=np.load(folder(s)/'xyz.npy',allow_pickle=False)
 if sha(x)!=inputs[s]['xyz']:raise RuntimeError('anchor mismatch')
 return x
"""
(rt/'local_inputs.py').write_text(p)
p=(Z/'runtime/session.py').read_text()
p=p.replace("P=Path(__file__).resolve().parents[1]","LOCAL=Path(__file__).resolve().parent\nP=LOCAL.parents[1]/'gsn-v29'\nsys.path.insert(0,str(P/'runtime'))")
p=p.replace("        return importlib.import_module('common')","""        spec=importlib.util.spec_from_file_location('base',LOCAL/'local_inputs.py')
        base=sys.modules['base']=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        return importlib.import_module('common')""")
(rt/'session.py').write_text(p)
L=N.parents[1]/'local-gsn'
text=(L/'v29.cjs').read_text().replace("../outputs/gsn-v29","../outputs/gsn-v33").replace("res.gsnRelease||'gsn-v29'","res.gsnRelease||'gsn-v33'")
(L/'v33.cjs').write_text(text)
text=(L/'serve.cjs').read_text()
if 'decode33' not in text:
 text=text.replace("const decode28=","const decode33=require('./v33.cjs');\nconst decode28=")
 text=text.replace("return decode29(req,res,u.pathname.slice('/api/v28/'.length))\n    }","return (res.gsnRelease==='gsn-v33'?decode33:decode29)(req,res,u.pathname.slice('/api/v28/'.length))\n    }")
 assert 'decode33:decode29' in text
 (L/'serve.cjs').write_text(text)
print('Frozen address sets',len(info))
