"""Fit W14 clocks against each candidate geometry. No old threshold is carried forward."""
from emit import *
import time
sys.path.insert(0,str(O/'gsn-v14/code'))
import time12 as tm,fit_terminal14 as term
def run(i):
 s,arm=i;src=V/'work/models'/s;base=V/'work'/arm
 for _ in range(600):
  if (src/'arcs.json').is_file():break
  time.sleep(1)
 for p in ('eval','models/time12','models/end14'): (base/p).mkdir(exist_ok=True,parents=True)
 adj=base/f'eval/{s}.adj'
 if not adj.exists():adj.symlink_to(src/(arm+'.adj'))
 assert adj.samefile(src/(arm+'.adj'))
 for module in [tm,term]:
    module.PLY=D/'coverage/ply';module.ADJ=base/'eval';module.DEST=base/'models/time12'
 term.target=base/'models/end14'
 if not (term.target/f'{s}_sam2.json').exists():
  tm.run((s,'sam2',min(65536,js(Q/f'metrics/coverage/lift/{s}.json')['valid']),True))
  term.train14((s,'sam2'))
 m=js(tm.DEST/f'{s}_sam2.json');end=js(term.target/f'{s}_sam2.json')
 assert m['adj_sha']==end['adj']==sha(adj.read_bytes())==js(src/'arcs.json')[arm]['adj']
 assert m['feature_sha']==end['feature']==js(D/f'coverage/ready/{s}.json')['feature_sha']
 print(s,arm,flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(5)as pool:list(pool.map(run,[(s,a)for s in sorted(js(V/'metrics/masked/plan.json'),key=lambda s:-js(D/f'coverage/ready/{s}.json')['n'])for a in ['arc','direction']]))

