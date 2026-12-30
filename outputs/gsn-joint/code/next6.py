"""Learn visible continuation directly, without a manually combined inference gate."""
from predict6 import *
from table6 import write,read,summary
def run():
 import train6 as t,shutil
 dst=TMP/'event';dst.mkdir(exist_ok=True)
 t.MODEL=t.MET=HERE/'models/event';t.MODEL.mkdir(exist_ok=True)
 for sc in SCENES:
  shutil.copyfile(HERE/f'models/surface_{sc}.json',t.MODEL/f'surface_{sc}.json')
  probe(sc,True,dst)
  with np.load(dst/f'train6_{sc}.npz')as r,np.load(TMP/f'train6_{sc}.npz')as ref:
   for k in ('seeds','group','folds'):assert np.array_equal(r[k],ref[k])
   assert np.allclose(r['x'][:,:,2:],ref['x'][:,:,2:],atol=1e-6)
 t.TMP=dst
 t.fit('event',*t.samples(True))
 audit=[]
 for sc in SCENES:
  d=Decoder(sc,next_view=True);tasks=eval6.tasks(sc)
  d.params['joint']=np.fromfile(t.MODEL/'event.bin','<f4')
  v=d.clicks([r['seed']for r in tasks],'joint',mode=0)
  np.savez(dst/(sc+'.npz'),event__offsets=np.r_[0,np.cumsum([len(a)for a in v])],event__ids=np.concatenate(v))
  audit +=[dict(**r,method='event',n=len(a),sha256=digest(a))for r,a in zip(tasks,v)]
 write(HERE/'metrics/event_ids6.csv',audit)
if __name__=='__main__':
 if 'report'in sys.argv:write(HERE/'metrics/event6.csv',summary(HERE/'experiment/event'))
 else:run()
