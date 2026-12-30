"""One neural field per process. No images or label sources are used to generate a candidate prediction."""
from paths import *
import tempfile,csv,subprocess
from concurrent.futures import ProcessPoolExecutor
ARMS=['F24','F25','Bridge26','Scale26','Bias26','F26','U14']
def prepare(s,t,arm,seeds,td,check=False):
 td=Path(td);k=f'{s}_{t}';assert arm in ARMS
 native=arm not in ('F24','U14')
 x,f,_,meta=inputs(s,t);n=len(x);a=M/('native' if native else 'refit')
 g=np.fromfile(a/'adj'/(t if native else '')/f'{s}.adj','<u4').reshape(n,12)
 rec=read(a/f'time12/{k}.json');end=read(a/f'end14/{k}.json')
 assert rec['feature_sha']==sha(f)==end['feature'] and rec['xyz_sha']==sha(x) and sha(g)==rec['adj_sha']==end['adj']
 arrays=dict(xyz=x,f=f,adj=g);core=R/'ref24/code/core.cjs'
 ref=None;w=rec['w'];stage=0;gates=None
 if arm=='U14':
  ref=O/'gsn-v14/code/web12.cjs';core=O/'gsn-v18/ray/worker18.js'
  entry=read(O/'gsn-v14/ray/data10/manifest.json')[s+'-'+t]
  assert entry['featureSha']==sha(f)
 else:
  folder=M/'own' if native else a/'links'
  y=read(folder/f'{k}.json')
  assert y['feature']==sha(f) and y['xyz']==sha(x) and y['adj']==sha(g)
  name='F25'if native else 'F24'
  with np.load(folder/f'{k}.npz') as u:c,W=u['codes'],u[name]
  assert sha(c)==y['codes'] and sha(W)==y[name]
  if native:
   r=read(M/f'receiver/{k}.json')
   assert r['feature']==sha(f) and r['codes']==sha(c) and r['W']==sha(W)
   w=r['w']
  arrays.update(codes=c,W=W)
  if arm.endswith('26'):
   core=R/'code/core26.cjs'
   stage=ARMS.index(arm)-1
   z=read(M/f'surface/{k}.json')
   with np.load(M/f'surface/{k}.npz')as surf:
    arrays['bridge']=surf['bridge']
    assert z['contacts']==sha(arrays['bridge']) and z['source']==sha(f) and z['codes']==sha(c)
    if stage>=2:
     arrays['scale']=surf['scale']
     h=read(M/f'gates/{k}.json')
     assert h['prior']==sha(W) and h['codes']==sha(c) and h['scale']==sha(arrays['scale'])==z['scales'] and h['w']==w
     with np.load(M/f'gates/{k}.npz')as a:
      arrays['sourceRow']=a['row'];assert sha(a['row'])==h['row']
      if stage>=3:
       arrays['bias']=a['bias'];assert sha(a['bias'])==h['bias']
       gates=[h['offset'],h['inhibition'],h['shunt']if stage==4 else 0.]
 req=dict(scene=s,teacher=t,method=arm,check=check,stage=stage,gates=gates,w=w,end=end['sphere'],core=str(core),core_sha=sha(core.read_bytes()),
           reference=str(ref)if ref else None,seeds=list(map(int,seeds)),sha={k:sha(v)for k,v in arrays.items()})
 write(td/'req.json',req)
 for key,v in arrays.items():v.tofile(td/key)
 return req
def launch(job):
 s,t,arm,smoke=job;k=f'{s}_{t}';start=time.monotonic()
 if smoke:
  x,f,_,_=inputs(s,t)
  seeds=np.random.default_rng(42621).choice(np.flatnonzero((f**2).sum(1)>.5),8,replace=False).tolist()
 else:
  rows=[i for i in csv.DictReader((R/'judge/seeds.csv').open(encoding='utf-8-sig'))if (i['scene'],i['teacher'])==(s,t)]
  rows.sort(key=lambda a:int(a['q']));assert [int(i['q']) for i in rows]==list(range(len(rows))) and rows
  seeds=[int(i['seed']) for i in rows]
 with tempfile.TemporaryDirectory(dir=R/'work')as td:
  td=Path(td);req=prepare(s,t,arm,seeds,td,check=smoke and arm not in ('F24','U14'))
  subprocess.run(['node',str(R/'code/forward.cjs'),str(td)],check=True)
  q=read(td/'result.json');q.update(scene=s,teacher=t,feature=req['sha']['f'],xyz=req['sha']['xyz'],w=req['w'],readout=req['end'],stage=req['stage'],gates=req['gates'])
  if not smoke:
   assert q['n']==(td/'xyz').stat().st_size//12 and q['graph']==req['sha']['adj']
   ids=[np.fromfile(td/f'ids{i}','<i4')for i in range(len(rows))]
   for i,y in enumerate(ids):assert sha(y)==q['out'][i]['ids'] and len(y)==len(np.unique(y))
   def series(key):return np.stack([np.fromfile(td/(key+str(i)),'u1')for i in range(len(rows))])
   a={key:np.array([o['ev'][key]for o in q['out']],'i4')for key in ['same','cross','terminal']}
   name=k+'_'+arm;dest=R/f'predictions/{name}.npz';tmp=dest.with_suffix('.part')
   with tmp.open('wb')as fd:np.savez_compressed(fd,ids=np.concatenate(ids),offsets=np.cumsum([0]+list(map(len,ids))),seeds=np.array(seeds,'i4'),
                    ms=np.array([o['ms']for o in q['out']]),touched_bits=series('touch'),fired_bits=series('fire'),**a)
   tmp.replace(dest);q.update(prediction_sha=sha(dest.read_bytes()))
   write(R/f'metrics/events/{name}.json',q)
  else:write(R/f'metrics/mechanism/{k}_{arm}.json',q)
 print(k,arm,round(time.monotonic()-start,2),flush=True)
 return q['n']
if __name__=='__main__':
 smoke='--smoke' in sys.argv
 if not smoke:
  from lock import verify
  verify()
 if '--sample' in sys.argv:jobs=[(*TAGS[0],arm,smoke)for arm in ARMS]
 elif smoke:jobs=[(*pair,'F26',True)for pair in TAGS]
 else:jobs=[(*pair,arm,False)for arm in (['U14'] if '--external' in sys.argv else ARMS[:-1])for pair in TAGS]
 with ProcessPoolExecutor(int(os.environ.get('V26_WORKERS',7)))as pool:
  print('finished',len(list(pool.map(launch,jobs))))
