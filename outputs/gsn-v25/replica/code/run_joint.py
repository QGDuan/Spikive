"""Run one independent click per source. The optional historical arm is evaluation-only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'code'))
from paths import *
E=R/'replica'
from lock import verify,digests
from datetime import datetime,timezone
import tempfile,csv,subprocess
from concurrent.futures import ProcessPoolExecutor
ARMS=['F24','Harm25','Own25','F25','Joint25','U14']
def launch(job):
 s,t,arm,smoke=job;k=f'{s}_{t}';start=time.monotonic()
 native=arm in ('F25','Own25','Joint25')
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
   mult=arm in ('F25','Own25','Joint25')
   W=q['F25'] if mult else z['F24']
   assert sha(W)==(y['F25'] if mult else old['F24'])
   if arm=='F25':
    r=read(M/f'receiver/{k}.json')
    assert r['feature']==sha(f) and r['codes']==sha(c) and r['W']==sha(W)
    w=r['w']
   if arm=='Joint25':
    r=read(E/f'models/{k}.json')
    with np.load(E/f'models/{k}.npz')as J:W=J['W']
    from receiver import t as time12
    assert r['feature']==sha(time12.unit(f)) and rec['feature_sha']==sha(f)
    assert r['W']==sha(W) and r['codes']==sha(c) and r['adj']==sha(g)
    w=r['w']
   arrays.update(codes=c,W=W)
 if smoke:
  seeds=np.random.default_rng(90611).choice(np.flatnonzero((f**2).sum(1)>.5),6,replace=False).tolist()
 else:
  rows=[i for i in csv.DictReader((E/'judge/seeds.csv').open(encoding='utf-8-sig'))if (i['scene'],i['teacher'])==(s,t)]
  rows.sort(key=lambda a:int(a['q']));assert [int(i['q']) for i in rows]==list(range(len(rows))) and rows
  seeds=[int(i['seed']) for i in rows]
 req=dict(scene=s,teacher=t,method=('F25' if arm=='Joint25' else arm),check=smoke and arm=='Joint25',w=w,end=end['sphere'],core=str(core),core_sha=sha(core.read_bytes()),
           reference=str(ref)if ref else None,seeds=seeds,sha={k:sha(v)for k,v in arrays.items()})
 with tempfile.TemporaryDirectory(dir=R/'work')as td:
  td=Path(td);write(td/'req.json',req)
  for key,v in arrays.items():v.tofile(td/key)
  subprocess.run(['node',str(R/'code/forward.cjs'),str(td)],check=True)
  q=read(td/'result.json');q.update(kernel=q["method"],method=arm,scene=s,teacher=t,feature=sha(f),xyz=sha(x),w=w,readout=end['sphere'])
  if not smoke:
   assert q['n']==n and q['graph']==sha(g)
   ids=[np.fromfile(td/f'ids{i}','<i4')for i in range(len(rows))]
   for i,y in enumerate(ids):assert sha(y)==q['out'][i]['ids'] and len(y)==len(np.unique(y))
   def series(key):return np.stack([np.fromfile(td/(key+str(i)),'u1')for i in range(len(rows))])
   a={key:np.array([o['ev'][key]for o in q['out']],'i4')for key in ['same','cross','terminal']}
   name=k+'_'+arm;dest=E/f'predictions/{name}.npz';tmp=dest.with_suffix('.part')
   with tmp.open('wb')as fd:np.savez_compressed(fd,ids=np.concatenate(ids),offsets=np.cumsum([0]+list(map(len,ids))),seeds=np.array(seeds,'i4'),
                    ms=np.array([o['ms']for o in q['out']]),touched_bits=series('touch'),fired_bits=series('fire'),**a)
   tmp.replace(dest);q.update(prediction_sha=sha(dest.read_bytes()))
   write(E/f'metrics/events/{name}.json',q)
  else:write(E/f'metrics/mechanism/{k}_{arm}.json',q)
 print(k,arm,round(time.monotonic()-start,2),flush=True)
 return q['n']
if __name__=='__main__':
 verify()
 p=E/'metrics/plan.json'
 if '--seal' in sys.argv:
  assert not p.exists() and not (E/'judge/reference.csv').exists()
  assert not list((E/'predictions').glob('*.npz'))
  assert len(list((E/'models').glob('*.npz')))==32
  files=[*(E/'models').glob('*'),*(E/'code').glob('*.py'),R/'metrics/plan.json',E/'metrics/fit.json']
  plan=dict(preflight_sha=sha((E/'logs/preflight/plan.json').read_bytes()),correction='Compare recorded normalized feature hash with normalized feature and recheck raw feature separately. Only input integrity assertion changed. No changes to architecture, data, weights or estimand.',utc=datetime.now(timezone.utc).isoformat(),arms=ARMS,primary='Joint25',
   comparison='F24, Harm25, Own25, F25 on the same new cohort. U14 only external reference. Main 66 results already observed, no mask or score enters learning. This supplementary test is on new query locations in known scenes.',
   hypothesis='Reciprocal feature competitions estimate source-specific short vs long transmission while calibrating B. Primary paired estimand Joint25 minus F24, all in-frame, equal scene, encoder, object, click, view, plus size and exact-peak breakdowns.',
   sha=digests(files))
  write(p,plan);print(sha(p.read_bytes()),flush=True);sys.exit()
 d=read(p)
 for f,h in d['sha'].items():assert sha((R/f).read_bytes())==h
 if '--smoke' in sys.argv:
  jobs=[(*p,'Joint25',True)for p in TAGS]
 else:
  seeds=E/'judge/seeds.csv';queries=E/'objects/query25.csv'
  assert len(seeds.read_text().splitlines())==4*(len(queries.read_text().splitlines())-1)+1
  assert sha(queries.read_bytes())==read(E/'objects/lock.json')['query_sha']
  lock=E/'metrics/cohort.json';files=[seeds,queries,E/'objects/lock.json',p]
  if not lock.exists():write(lock,dict(sha=digests(files)))
  assert read(lock)['sha']==digests(files)
  jobs=[(*pair,a,False)for a in (['U14']if '--external' in sys.argv else ARMS[:-1])for pair in TAGS]
 with ProcessPoolExecutor(int(os.environ.get('V25_WORKERS',8)))as pool:
  print('finished',len(list(pool.map(launch,jobs))))
 if '--external' in sys.argv:
  assert len(list((E/'predictions').glob('*.npz')))==len(ARMS)*32
  write(E/'metrics/predictions.json',dict(sha=digests([*(E/'predictions').glob('*.npz'),*(E/'metrics/events').glob('*.json')])))
