"""Exclude each physical environment from receiver fitting. Frozen scene graph still available."""
from predict6 import *
from table6 import read,write,summary
def learn(subset):
 import train6 as t, shutil
 dst=TMP/'outside';dst.mkdir(exist_ok=True)
 t.SCENES=[s for s in SCENES if s not in subset]
 t.MODEL=HERE/'models/loo'/'_'.join(subset);t.MODEL.mkdir(parents=True,exist_ok=True)
 t.MET=t.MODEL
 for sc in t.SCENES:shutil.copyfile(HERE/f'models/surface_{sc}.json',t.MODEL/f'surface_{sc}.json')
 print('excluding',subset,'training',t.SCENES,flush=True)
 t.fit('joint',*t.samples())
 for sc in subset:
  d=Decoder(sc);rows=eval6.tasks(sc)
  d.params['joint']=np.fromfile(t.MODEL/'joint.bin','<f4')
  v=d.clicks([r['seed'] for r in rows],'observed')
  digest_rows=[dict(**b,n=len(a),sha256=digest(a)) for a,b in zip(v,rows)]
  save(dst/(sc+'.csv'),digest_rows)
  np.savez(dst/f'{sc}.npz',outside__offsets=np.r_[0,np.cumsum([len(x) for x in v])],outside__ids=np.concatenate(v))
  print(sc,sum(map(len,v)),flush=True)
if __name__=='__main__':
 if 'report'in sys.argv:
  result=summary(HERE/'experiment/outside')
  write(HERE/'metrics/outside6.csv',result)
  write(HERE/'metrics/outside_ids6.csv',[r for sc in SCENES for r in read(TMP/'outside'/(sc+'.csv'))])
 else:
  for sc in SCENES:
   if sc!='lounge':learn(['room','lounge'] if sc=='room' else [sc])
