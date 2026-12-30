"""Build an allowlisted cloud per model. No mask rows, camera affinities, learned mask receivers or token dictionaries."""
from w10base import Pack,sha,SCENES,TEACHERS
import sys,os,json,zlib,numpy as np,hashlib,shutil,time,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
Z=Path(__file__).resolve().parents[1]
OLD=Z.parent/'gsn-v10'
origin=OLD/'ray'
site=Z/'ray'
src=origin/'data10'
dst=site/'data10'
boot=json.loads((origin/'boot10.js').read_text()[12:-1])
packs=boot['packs']
def read(m):
  b=b''.join((src/k).read_bytes()for k in m['parts'])
  assert sha(b)==m['sha']
  raw=zlib.decompress(b)
  assert len(raw)==m['raw']
  return raw
def unpack(raw,m,k):
  off,t,n,tr=m['map'][k];width=np.dtype(t).itemsize
  x=np.frombuffer(raw,'u1',width*n,off)
  if tr:x=x.reshape(width,n).T.copy()
  return x.view(t).reshape(-1)
def pack(key):
  m=packs[key]
  stage=key.split('-')[-1]
  if stage in ('gs','pose'):
    for i in m['parts']:
      shutil.copy2(src/i,dst/i)
    y={k:m[k] for k in ['n','sha','map','raw','parts','packed','kind']}
    if stage=='pose':y['teacher']=m['teacher']
    return key,y
  e=Pack();raw=read(m)
  keys=(['adj']+[k for k in m['map'] if k.startswith('pick')])if stage=='geo'else['books','codes']
  for k in keys:
    e.add(k,unpack(raw,m,k))
  e.save(m['n'],dst,key,6)
  file=dst/(key+'.json')
  y=json.loads(file.read_text());file.unlink()
  if stage!='geo':
    for k in ['teacher','plySha','featureSha','geometrySha']:y[k]=m[k]
    y['levels']=y['map']['codes'][2]//m['n']
  return key,y
def base():
  site.mkdir(exist_ok=True)
  dst.mkdir(exist_ok=True)
  for fld in ['photos','vendor','preview','latent']:shutil.copytree(origin/fld,site/fld,dirs_exist_ok=True)
  for fname in ['w10cache.js','w10splat.js','synapse10.js','model10.js','local9.js','examples6.json','cameras9.json','studio9.css']:
    shutil.copy2(origin/fname,site/fname)
  with ProcessPoolExecutor(max_workers=4)as pool:d=dict(pool.map(pack,packs))
  assert len(d)==80
  (Z/'models/base11.json').write_text(json.dumps(d))
  cat={}
  for k,m in d.items():cat[k.split('-')[-1]]=cat.get(k.split('-')[-1],0)+m['packed']
  print(cat,sum(cat.values()),sum(f.stat().st_size for f in site.rglob('*') if f.is_file()))
if __name__=='__main__':base()
