"""Post hoc isolation, no fitting. Pin the original feature/angular histogram per scene."""
from emit import *
Z=V/'work/isolate'
def derivative():
 s=(V/'code/pulse.cjs').read_text()
 assert s.count(' const net=W14.makePure11(')==1
 s=s.replace(' const net=W14.makePure11(',''' if(config.pin){
   const base=cloud(config.pin),t=W14.makePure11(base,base.f,'learned-odds').stats;
   d.histogram14=[t.threshold,t.low,t.median,t.pos,t.neg]
 }
 d.disableFar=!!config.noRing;d.disableSH=!!config.flat;
 const net=W14.makePure11(''')
 (V/'code/isolate.cjs').write_text(s)
def experiment(s):
 Z.mkdir(exist_ok=True,parents=True)
 f=js(V/f'work/models/{s}/main.json');c=f['Dense45']
 m=dict(W14={},FeaturePin=f['SwapF']|dict(pin='fit'),RangePin=f['Range']|dict(pin='fit'),W14NoRing=dict(noRing=True),Dense45=c,DenseNoRing=c|dict(noRing=True),DenseFlat=c|dict(flat=True),DenseArcPin=c|dict(pin='dense',file=f['V30masked']['file']),DenseNoTail=c|dict(read14=[-1,0,0,0]))
 # Reuse the training geometry only. Both evaluation cohorts provide ID arrays only.
 a=js(V/'judge/seeds.json')[s];b=js(V/'judge/extra/seeds.json').get(s,[]);seeds=a+b
 with tempfile.TemporaryDirectory(dir=V/'work')as tmp:
  rec=json.loads(subprocess.check_output(['node','--expose-gc',str(V/'code/isolate.cjs'),s],input=json.dumps(dict(seeds=seeds,dest=tmp,methods=m)).encode()))
  val={}
  for k,d in rec.items():
   v=(Path(tmp)/(k+'.bin')).read_bytes();assert sha(v)==d['sha']
   val[k]=np.frombuffer(v,'u1').reshape(len(seeds),-1)
   base=rec['W14' if k in ('FeaturePin','RangePin','W14NoRing','W14')else'Dense45']
   assert d['threshold']==base['threshold']and d['W']==base['W'] and d['codes']==base['codes']
   if k in ('W14','Dense45'):
    with np.load(V/f'predictions/{s}.npz')as y:assert np.array_equal(val[k][:len(a)],y[k])
    if b:
     with np.load(V/f'extra/{s}.npz')as y:assert np.array_equal(val[k][len(a):],y[k])
  save(Z/f'{s}.json',dict(seeds=seeds,methods=rec))
  with (Z/f'{s}.pending').open('wb')as t:np.savez_compressed(t,**val)
  (Z/f'{s}.pending').rename(Z/f'{s}.npz')
  print(s,len(seeds),flush=True)
if __name__=='__main__':
 derivative()
 with ProcessPoolExecutor(5)as pool:list(pool.map(experiment,sorted(js(V/'metrics/freeze.json')['items'])))

