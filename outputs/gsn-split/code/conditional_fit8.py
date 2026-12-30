"""Learn candidate prior and then a distinct conditional propagation gate.
Use a physical surface target conditioned on the *proposal*, not the raw winner.
The same learned prior is frozen during the second training stage.
"""
from anchor8 import *
import train6 as t
def fit(name):
 tag=name+'_cascade';path=TMP/'fit'/tag;dest=MODELS/tag;prior=MODELS/name
 for p in path,dest:p.mkdir(exist_ok=True,parents=True)
 if not (dest/'stop.json').exists():
  t.MODEL=t.MET=dest;t.TMP=path
  for sc in plan:
   z=open_scene(sc,name)
   z.prompts=Anchor(z,prior,True)
   info=json.loads((prior/f'surface_{sc}.json').read_text())
   assert z.frozen_sha==info['semantics']
   info['selector']=j.digest((prior/'selector.bin').read_bytes())
   (dest/f'surface_{sc}.json').write_text(json.dumps(info))
   j.probe(sc,dest=path,decoder=z)
   assert j.digest(z.f.f)==info['semantics']
   del z;gc.collect()
  t.fit('joint',*t.samples())
  (dest/'joint.bin').replace(dest/'stop.bin')
  (dest/'joint.json').replace(dest/'stop.json')
 for sc in plan:
  z=open_scene(sc,name)
  z.prompts=Anchor(z,prior,True)
  z.params['joint']=np.fromfile(dest/'stop.bin','<f4')
  run(z,tag)
  del z;gc.collect()
if __name__=='__main__':fit(sys.argv[1])
