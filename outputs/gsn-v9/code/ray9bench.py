"""Compare actual JS payloads on identical camera rays with full 32-D and legacy results."""
from pathlib import Path
import os,numpy as np,sys,hashlib,json,csv,itertools
V=Path(__file__).resolve().parents[1]
T=Path(os.environ.get('GSN_RAY_TMP','/dev/shm/gsn9/ray'))
T.mkdir(parents=True,exist_ok=True)
M=V/'metrics'
with open(V.parent/'gsn-split/metrics/timing8.csv',encoding='utf-8-sig') as f:
 base=[q for q in csv.DictReader(f)if q['method'] in ('live_base','live_cascade')]
scenes=list(json.loads((V/'ray/cameras9.json').read_text()))
def old(sc,tag='V'):
 return sorted([q for q in base if q['method']==('live_base'if tag=='V'else'live_cascade')and q['scene']==sc],key=lambda x:int(x['index']))
queries={sc:[{k:int(q[k])for k in ('src','x','y')}for q in old(sc)]for sc in scenes}
(T/'tasks.json').write_text(json.dumps(queries))
if '--init'in sys.argv:sys.exit()
def write(name,qs):
 with open(M/(name+'.csv'),'w',encoding='utf-8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(qs[0]));w.writeheader();w.writerows(qs)
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
results=[]
for path in sorted((T/'ids').glob('*.json')):
 sc,t,tag=path.stem.split('_')
 raw=np.fromfile(path.with_suffix('.bin'),'<i4')
 seeds,ns,ms,cpu,layers=np.asarray(json.loads(path.read_text())).T
 offsets=np.r_[0,ns.astype('i8').cumsum()];seeds=seeds.astype('i4')
 assert offsets[-1]==len(raw)
 new=[raw[a:b] for a,b in zip(offsets,offsets[1:])]
 if t=='live':
  orig=old(sc,tag);expected=np.array([int(q['seed'])for q in orig])
 else:
  p=V/f'general9/ids/{sc}_{t}_{tag}.npz'
  if not p.exists():continue
  with np.load(p)as archive:
   idx=archive['offsets'];seq=archive['ids'];expected=archive['seeds']
   orig=[seq[a:b]for a,b in zip(idx,idx[1:])]
  np.savez_compressed(path.with_suffix('.npz'),ids=raw,offsets=offsets,seeds=seeds,ms=ms,cpu_ms=cpu,layers=layers.astype('i4'),blocked=np.zeros(len(ms),'i4'))
 assert len(seeds)==len(expected)
 for i,(q,r,s)in enumerate(zip(queries[sc],new,orig)):
  n0=int(s['count'])if t=='live'else len(s)
  exact=int(sha(r)==s['sha256']if t=='live'else np.array_equal(r,s))
  jac=''if t=='live'else (len(np.intersect1d(r,s,assume_unique=True))/len(np.union1d(r,s))if len(r)+len(s)>0 else 1.)
  results.append(dict(scene=sc,teacher=t,method=tag,index=i,**q,seed=seeds[i],reference_seed=expected[i],seed_match=int(seeds[i]==expected[i]),n=len(r),reference_n=n0,ordered_exact=exact,jaccard=jac,ms=ms[i],cpu_ms=cpu[i],waves=int(layers[i])))
write('ray9rays',results)
summary=[]
for t,tag in sorted(set((r['teacher'],r['method'])for r in results)):
 rows=[r for r in results if r['teacher']==t and r['method']==tag]
 a=np.array([r['jaccard']for r in rows if r['jaccard']!=''])
 v=dict(teacher=t,method=tag,n=len(rows),exact=sum(q['ordered_exact']for q in rows),seed_match=sum(q['seed_match']for q in rows),mean_jaccard=a.mean()if len(a)else'',median_jaccard=np.median(a)if len(a)else'',median_ms=np.median([q['ms']for q in rows]),p95_ms=np.percentile([q['ms']for q in rows],95))
 summary.append(v);print(v)
write('ray9bench',summary)
