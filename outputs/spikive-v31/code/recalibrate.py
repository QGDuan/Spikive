"""Post-hoc, independent study, trained only on actual single-click events and V43 responses.
No reference data enters fitting. Prediction accepts only a validated scene and an array of physical IDs."""
import sys,os
from pathlib import Path
T=Path(__file__).resolve().parents[1];W=T/'study'
sys.path.insert(0,str(T/'free/code'))
from train31 import *
from collections import defaultdict
from datetime import datetime,timezone
def train(s):
 path=W/f'models/{s}.json'
 if path.exists():return
 start=now()
 with t.no_grad():
  e=scene(s);R=statistics(e);a=Context(e,R,A);b=Context(e,R,H);dst=cpu(e.g)
 models={};audit={}
 for policy in ['Spectrum','Contrast']:
  with t.no_grad():r,trace=acquire(e,None,policy,(a,b),dst,0,32,320)
  audit[policy]=trace
  # 'Charge' in the frozen source uses the maximum contribution of one full pulse.
  for mode in ['Compress','Charge']:
   f=fit(r,mode);f['policy']=policy
   if policy=='Spectrum'and mode=='Compress':
    assert f==read(U/f'data/{s}.json')['models']['OnePass']
   models[policy+mode]=f
  del r
 assert sha(cpu(e.token))==e.lock['token']
 save(path,dict(scene=s,source=e.lock,models=models,default='ContrastCharge',trace=audit,elapsed_ms=now()-start))
 print('fit',s,len(models),round((now()-start)/1000,3),flush=True)
@t.inference_mode()
def predict(s,groups):
 p=W/f'models/{s}.json';cfg=read(p)
 assert hd(p)==read(W/'freeze.json')['models'][s]
 f=Field(s,cfg)
 for mode in cfg['models']:f.prepare(mode)
 for tag,ids in groups.items():
  if s not in ids:continue
  out=defaultdict(list);log=[]
  for i in ids[s]:
   for k in cfg['models']:
    y=f.one(i,k)
    out[k].append(pack(y['ids'],f.n))
    log.append(dict(id=i,mode=k,n=len(y['ids']),sha=sha(y['ids']),observed=y['observed'],cross=int(y['needs'].sum()),touched=int(y['seen'].sum())))
  with np.load(U/tag/f'{s}.npz')as a:assert np.array_equal(np.stack(out['SpectrumCompress']),a['V31'])
  b=W/tag;b.mkdir(parents=True,exist_ok=True)
  np.savez_compressed(b/f'{s}.npz',**{k:np.stack(d)for k,d in out.items()})
  save(b/f'{s}.json',log)
 print('predicted',s,flush=True)
if __name__=='__main__':
 os.environ['V31_GRAPH']='1';setup()
 if sys.argv[1]=='fit':
  for s in all_scenes:train(s);t.cuda.empty_cache()
  cfg=dict(frozen=datetime.now(timezone.utc).isoformat(),design='Post-hoc 2-by-2 training control. Primary contrast-charge, no tuning by scene or target.',models={s:hd(W/f'models/{s}.json') for s in all_scenes})
  save(W/'freeze.json',cfg)
 else:
  groups={k:read(T/'judge'/f) for k,f in [('predictions','seeds.json'),('new','new-seeds.json'),('new-extra','extra-new-seeds.json'),('new-reserve','reserve-new-seeds.json')]}
  for s in all_scenes:predict(s,groups);t.cuda.empty_cache()

