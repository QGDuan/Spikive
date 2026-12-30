"""Pair the original V14 registered rays with the other reconstruction of each physical scene.
Only the preregistered pixel coordinate and source view are inputs to the predictions."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pairs import *
import subprocess,hashlib
Y=H/'gold/paired';Y.mkdir(exist_ok=True,parents=True)
T=Path((_sp_data + '/gsn-v34'))
def sha(x):return hashlib.sha256(x).hexdigest()
def plan(s):
 core=names[s];cams=get(s);M=O/'gsn-v14/fresh/metrics'
 rays=[r for r in rows(M/'fresh14_rays.csv')if r['scene']==core]
 assert sha((M/'fresh14_rays.csv').read_bytes())==read(H/'gold/proof.json')['registered']['rays']
 z=[]
 for q,r in enumerate(rays):
  v,x,y=map(int,(r['src'],r['x'],r['y']));c=cams[v];assert c['mode']!='sim3'
  a,b=mapping(c,float(x),float(y))
  z.append(dict(q=q,src=v,x=float(a),y=float(b),x0=x,y0=y,idx=int(r['idx']),draw=int(r['draw'])))
 write(Y/'rays'/(s+'.json'),z);write(Y/'cameras'/(s+'.json'),cams)
def run(s):
 if s=='scan24':return
 d=Y/s;d.mkdir(exist_ok=True,parents=True)
 if (d/'sealed.json').exists():return
 plan(s)
 for arm,path in [('v33',N/'current'/('d_'+s)),('v34',T/'surface'/s)]:
  hits=json.loads(subprocess.check_output(['node',H/'code/pixel.cjs',Y,s,path,'new']))
  write(d/(arm+'.json'),dict(hit=[int(x[0])for x in hits],sha=read(path/'sam2.json')['ply_sha']))
 subprocess.run(['node',H/'code/gold_predict.cjs',s],check=True)
if __name__=='__main__':
 from concurrent.futures import ThreadPoolExecutor
 with ThreadPoolExecutor(4)as pool:list(pool.map(run,names))
