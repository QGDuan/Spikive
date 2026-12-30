"""Run one independent click per source. The optional historical arm is evaluation-only."""
from paths import *
import tempfile,csv,subprocess
from concurrent.futures import ProcessPoolExecutor
ARMS=['F24','Addr25','Harm25','Scale25','Own25','F25','U14']
def launch(job):
 s,t,arm,smoke=job;k=f'{s}_{t}';start=time.monotonic()
 native=arm in ('F25','Own25')
 x,f,_,meta=inputs(s,t);n=len(x);a=M/('native' if native else 'refit')
 g=np.fromfile(a/'adj'/(t if native else '')/f'{s}.adj','<u4').reshape(n,12)
 rec=read(a/f'time12/{k}.json');end=read(a/f'end14/{k}.json')
 assert rec['feature_sha']==sha(f)==end['feature'] and rec['xyz_sha']==sha(x) and sha(g)==rec['adj_sha']==end['adj']
 arrays=dict(xyz=x,f=f,adj=g);core=R/'ref24/code/core.cjs'
 ref=None;w=rec['w']
 if arm=='U14':
  ref=O/'gsn-v14/code/web12.cjs';core=O/'gsn-v18/ray/worker18.js'
  entry=read(O/'gsn-v14/ray/data10/manifest.json')[s+'-'+t]
  assert entry['featureSha']==sha(f)
 else:
  folder=M/('own' if native else 'links')
  y=read(folder/f'{k}.json');old=read(a/f'links/{k}.json')
  assert y['feature']==sha(f) and y['xyz']==sha(x) and y['adj']==sha(g)
  with np.load(a/f'links/{k}.npz')as z, np.load(folder/f'{k}.npz') as q:
   ck='Addr25' if arm=='Addr25' else 'codes'
   c=z[ck] if arm=='F24' else q[ck]
   assert sha(c)==(old if arm=='F24' else y)[ck]
   mult=arm in ('F25','Own25','Scale25')
   W=q['F25'] if mult else z['F24']
   assert sha(W)==(y['F25'] if mult else old['F24'])
   if arm=='F25':
    r=read(M/f'receiver/{k}.json')
    assert r['feature']==sha(f) and r['codes']==sha(c) and r['W']==sha(W)
    w=r['w']
   arrays.update(codes=c,W=W)
 if smoke:
  seeds=np.random.default_rng(90611).choice(np.flatnonzero((f**2).sum(1)>.5),6,replace=False).tolist()
 else:
  rows=[i for i in csv.DictReader((R/'judge/seeds.csv').open(encoding='utf-8-sig'))if (i['scene'],i['teacher'])==(s,t)]
  rows.sort(key=lambda a:int(a['q']));assert [int(i['q']) for i in rows]==list(range(len(rows))) and rows
  seeds=[int(i['seed']) for i in rows]
 req=dict(scene=s,teacher=t,method=arm,check=smoke and arm=='F25',w=w,end=end['sphere'],core=str(core),core_sha=sha(core.read_bytes()),
           reference=str(ref)if ref else None,seeds=seeds,sha={k:sha(v)for k,v in arrays.items()})
 with tempfile.TemporaryDirectory(dir=R/'work')as td:
  td=Path(td);write(td/'req.json',req)
  for key,v in arrays.items():v.tofile(td/key)
  subprocess.run(['node',str(R/'code/forward.cjs'),str(td)],check=True)
  q=read(td/'result.json');q.update(scene=s,teacher=t,feature=sha(f),xyz=sha(x),w=w,readout=end['sphere'])
  if not smoke:
   assert q['n']==n and q['graph']==sha(g)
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
 if '--sample' in sys.argv:jobs=[(*TAGS[0],arm,smoke)for arm in ['F25','F24','U14']]
 elif smoke:jobs=[(*pair,'F25',True)for pair in TAGS]
 else:jobs=[(*pair,arm,False)for arm in (['U14'] if '--external' in sys.argv else ARMS[:-1])for pair in TAGS]
 with ProcessPoolExecutor(int(os.environ.get('V25_WORKERS',6)))as pool:
  print('finished',len(list(pool.map(launch,jobs))))
