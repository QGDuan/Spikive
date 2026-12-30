import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import sys,json,os,subprocess,hashlib,csv,tempfile
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
V=Path(__file__).resolve().parents[1];O=V.parent;Q=O/'gsn-v35';D=Path((_sp_data + '/gsn-v35'))
def js(p):return json.loads(Path(p).read_bytes())
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.part');t.write_text(json.dumps(x,indent=1,ensure_ascii=False,allow_nan=False));t.replace(p)
def sha(x):return hashlib.sha256(x).hexdigest()
def table(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w')as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def csvread(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def recipe(s,label):
 if not s.startswith('d_'):return dict(W14={})
 if label=='factors':
  return dict(W14={},SwapF=dict(F='coverage'),Range=dict(adj='stride'),Both=dict(F='coverage',adj='stride'),Cover=dict(base='coverage'),CoverRange=dict(base='coverage',adj='stride'),Stride=dict(base='stride'))
 root=V/'work/models'/s
 template=js(root/(label+'.json'))
 return template
def emit(task):
 s,label,target=task
 if target=='dev':
  seeds=list(js(Q/'judge/nomask/seeds.json')[s])
  c=Q/'paired/inputs'/(s[2:]+'.json')
  if c.exists():seeds.extend(m['hit'] for m in js(c)['queries'])
 else:seeds=js(V/('judge/extra/seeds.json'if target=='extra'else'judge/seeds.json'))[s]
 methods=recipe(s,label)
 d=V/('work/'+label if target=='dev' else 'extra'if target=='extra'else'predictions');d.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=V/'work')as temp:
  inp=json.dumps(dict(seeds=seeds,dest=temp,methods=methods)).encode()
  rec=json.loads(subprocess.check_output(['node','--expose-gc',str(V/'code/pulse.cjs'),s],input=inp))
  values={}
  for k,m in rec.items():
   data=(Path(temp)/(k+'.bin')).read_bytes();assert sha(data)==m['sha']
   a=np.frombuffer(data,dtype='u1').reshape(len(seeds),-1);values[k]=a
   n=m['n']
   assert all((seed<0 and not b.any()) or (0<=seed<n and np.unpackbits(b,count=n)[seed]) for b,seed in zip(a,seeds))
   if target=='dev' and k in ('W14','Cover','Stride'):
    f=Q/'judge';f=f/'direct' if k=='W14'else f/'experiments'/('coverage' if k=='Cover'else'stride')/('coverage' if k=='Cover'else'stride')
    with np.load(f/f'predictions/{s}.npz')as r:
     b=r['member_bits'];assert np.array_equal(a[:len(b)],b),(k,s)
  p=d/(s+'.npz')
  with p.with_suffix('.tmp').open('wb')as out:np.savez_compressed(out,**values)
  save(d/(s+'.json'),dict(scene=s,seeds=seeds,methods=rec,worker=sha((Q/'ray/worker29.js').read_bytes())))
  p.with_suffix('.tmp').replace(p)
  print(s,len(seeds),list(values),flush=True)
if __name__=='__main__':
 label,target=sys.argv[1:3]
 names=js(Q/'judge/nomask/seeds.json')if target=='dev' else js(V/('judge/extra/seeds.json'if target=='extra'else'judge/seeds.json'))
 with ProcessPoolExecutor(int(os.getenv('NPROC',5)))as pool:list(pool.map(emit,[(s,label,target)for s in (sys.argv[3:]or list(names))]))

