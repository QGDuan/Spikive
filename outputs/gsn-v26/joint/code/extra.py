"""Paired predictions without images, masks or previous model predictions."""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[2]/'code'))
from run import prepare as baseprep
from paths import *
from concurrent.futures import ProcessPoolExecutor
import tempfile,csv,subprocess
J=R/'joint'
ARMS=['GlobalB','PairW','JointWB','DendWB']
def prepare(s,t,arm,seeds,td,check=False):
 td=Path(td);k=f'{s}_{t}';stage=1+ARMS.index(arm)
 req=baseprep(s,t,'Bridge26',seeds,td)
 h=read(J/f'models/{k}.json')
 assert h['codes']==req['sha']['codes'] and h['prior']==req['sha']['W'] and h['G']==req['w'][3]
 orient=h[arm]['checksum']
 with np.load(J/f'models/{k}_{arm}.npz')as p:
  for name,code in orient.items():assert sha(p[name])==code
  gates=[float(p['offset'][0]),*p['shared'].tolist()]
  arrays={}
  if stage>1:
   with np.load(M/f'surface/{k}.npz')as q:scale=q['scale']
   assert h['scale']==sha(scale)
   arrays.update(scale=scale,indices=p['keys'].astype('<i4'),edge=p['edge'])
  if stage>=3:arrays.update(bias=p['bias'])
  if stage==4:arrays.update(temporal=p['temporal'])
  for key,v in arrays.items():
   req['sha'][key]=sha(v);v.tofile(td/key)
 core=J/'code/joint.cjs'
 req.update(method=arm,stage=stage,gates=gates,check=check,core=str(core),core_sha=sha(core.read_bytes()))
 write(td/'req.json',req)
 return req
def launch(job):
 s,t,arm,smoke=job;k=f'{s}_{t}';start=time.monotonic()
 if smoke:
  x,f,_,_=inputs(s,t)
  seeds=np.random.default_rng(42621).choice(np.flatnonzero((f**2).sum(1)>.5),5,replace=False).tolist()
 else:
  rows=[i for i in csv.DictReader((R/'judge/seeds.csv').open(encoding='utf-8-sig'))if (i['scene'],i['teacher'])==(s,t)]
  rows.sort(key=lambda a:int(a['q']));assert [int(i['q']) for i in rows]==list(range(len(rows))) and rows
  seeds=[int(i['seed']) for i in rows]
 with tempfile.TemporaryDirectory(dir=R/'work')as td:
  td=Path(td);req=prepare(s,t,arm,seeds,td,check=smoke)
  subprocess.run(['node',str(J/'code/forward.cjs'),str(td)],check=True)
  q=read(td/'result.json');q.update(scene=s,teacher=t,feature=req['sha']['f'],xyz=req['sha']['xyz'],w=req['w'],readout=req['end'],stage=req['stage'],gates=req['gates'])
  if not smoke:
   assert q['n']==(td/'xyz').stat().st_size//12 and q['graph']==req['sha']['adj']
   ids=[np.fromfile(td/f'ids{i}','<i4')for i in range(len(rows))]
   for i,y in enumerate(ids):assert sha(y)==q['out'][i]['ids'] and len(y)==len(np.unique(y))
   def series(key):return np.stack([np.fromfile(td/(key+str(i)),'u1')for i in range(len(rows))])
   a={key:np.array([o['ev'][key]for o in q['out']],'i4')for key in ['same','cross','terminal']}
   name=k+'_'+arm;dest=J/f'predictions/{name}.npz';tmp=dest.with_suffix('.part')
   with tmp.open('wb')as fd:np.savez_compressed(fd,ids=np.concatenate(ids),offsets=np.cumsum([0]+list(map(len,ids))),seeds=np.array(seeds,'i4'),
                    ms=np.array([o['ms']for o in q['out']]),touched_bits=series('touch'),fired_bits=series('fire'),**a)
   tmp.replace(dest);q.update(prediction_sha=sha(dest.read_bytes()))
   write(J/f'events/{name}.json',q)
  else:write(J/f'mechanism/{k}_{arm}.json',q)
 print(k,arm,round(time.monotonic()-start,2),flush=True)
 return q['n']
if __name__=='__main__':
 smoke='--smoke' in sys.argv
 if not smoke:
  from seal import verify
  verify()
 if '--sample'in sys.argv:jobs=[(*TAGS[0],arm,True)for arm in ARMS]
 elif smoke:jobs=[(*p,'DendWB',True)for p in TAGS]
 else:jobs=[(*p,m,False)for p in TAGS for m in ARMS]
 with ProcessPoolExecutor(11)as pool:print('finished',len(list(pool.map(launch,jobs))))
