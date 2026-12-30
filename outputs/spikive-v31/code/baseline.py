"""Exact V30 Workbench baselines, kept separate from training and masking-free branches."""
from pathlib import Path
import sys
T=Path(__file__).resolve().parents[1];V=T.parent/'spikive-v30'
sys.path.insert(0,str(V/'code'))
from emit import *
def baseline(arg):
 s,label=arg
 seeds=js(T/(f'judge/{label}/seeds.json'if label in ('extra','reserve')else'judge/seeds.json'))[s]
 d=T/(label if label in ('extra','reserve')else'predictions');d.mkdir(parents=True,exist_ok=True)
 p=d/(s+'.npz')
 cfg=recipe(s,'main')
 methods=dict(W14=cfg['W14'],V30Stable=cfg.get('Dense45',cfg['W14']))
 with tempfile.TemporaryDirectory(dir=T/'work')as temp:
  inp=json.dumps(dict(seeds=seeds,dest=temp,methods=methods)).encode()
  rec=json.loads(subprocess.check_output(['node','--expose-gc',str(V/'code/pulse.cjs'),s],input=inp))
  values={}
  for k,m in rec.items():
   data=(Path(temp)/(k+'.bin')).read_bytes();assert sha(data)==m['sha']
   a=np.frombuffer(data,dtype='u1').reshape(len(seeds),-1);values[k]=a
   n=m['n']
   assert all(0<=seed<n and np.unpackbits(b,count=n)[seed] for b,seed in zip(a,seeds))
  if not s.startswith('d_'):assert np.array_equal(values['W14'],values['V30Stable'])
  with p.with_suffix('.tmp').open('wb')as out:np.savez_compressed(out,**values)
  save(d/(s+'.json'),dict(scene=s,seeds=seeds,methods=rec,worker=sha((Q/'ray/worker29.js').read_bytes())))
  p.with_suffix('.tmp').replace(p)
  print(s,len(seeds),flush=True)
if __name__=='__main__':
 label=sys.argv[1]
 names=js(T/(f'judge/{label}/seeds.json'if label in ('extra','reserve')else'judge/seeds.json'))
 with ProcessPoolExecutor(3)as pool:list(pool.map(baseline,[(s,label)for s in (sys.argv[2:]or list(names))]))

