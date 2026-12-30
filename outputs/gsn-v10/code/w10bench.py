"""Read back packed CPU seeds against the corresponding native model traces."""
from w10base import *
import eval6 as ev
def init():
 tasks={}
 for sc in SCENES:
  qs=[{k:int(row[k])for k in ('src','x','y')}for row in ev.tasks(sc)]
  if os.getenv('W10_PICK')=='rgb':
   tasks[sc]=qs;continue
  for t in TEACHERS:
   # Only native ray seeds, never previous masks or responses.
   with np.load(N/f'general9/ids/{sc}_{t}_I.npz')as z:seeds=z['seeds']
   assert len(qs)==len(seeds)
   for q,seed in zip(qs,seeds):q[t]=int(seed)
   if os.getenv('W10_RAW_INPUT'):
    _,a=E.restore(sc,t);np.ascontiguousarray(a[:,61:93]).tofile(T/f'full-{sc}_{t}');del a
  tasks[sc]=qs
 (T/'tasks.json').write_text(json.dumps(tasks))
def summarize(tag,ref,kind):
 rows=[];proofs=[]
 for path in sorted((T/'ids').glob('*_'+tag+'.json')):
  sc,t,_=path.stem.split('_')
  data=json.loads(path.read_text());proof=data['proof']
  raw=np.fromfile(path.with_suffix('.bin'),'<i4')
  seeds,ns,ms,cpu,layers,blocked,*extra=np.asarray(data['timing']).T
  anchor,propagate=extra if extra else (np.full(len(ms),-1.),np.full(len(ms),-1.))
  offsets=np.r_[0,ns.astype('i8').cumsum()];seeds=seeds.astype('i4')
  assert offsets[-1]==len(raw)
  np.savez_compressed(path.with_suffix('.npz'),ids=raw,offsets=offsets,seeds=seeds,ms=ms,cpu_ms=cpu,layers=layers.astype('i4'),blocked=blocked.astype('i4'))
  branch=kind.split('+')[-1 if t in ('dinov3','radio') else 0]
  row_ref=ref.split('+')[-1 if t in ('dinov3','radio') else 0]
  target=V/f'general10/ids/{sc}_{t}_{row_ref}.npz' 
  if not target.is_file():continue
  meta=json.loads((V/f'models/general10/proof/{sc}_{t}_{branch}_edges.json').read_text())
  if row_ref in ('H','S') or os.getenv('W10_POLICY') in ('H','S'):
   code='_safe'if os.getenv('W10_PATCH')else ''
   meta=json.loads((V/f'models/general10/proof/{sc}_{t}_{branch}_sh{code}.json').read_text())
   if row_ref=='S' or os.getenv('W10_POLICY')=='S':meta['relay']=meta['hybrid']
  for k in ['local','relay']:proof[k+'_exact']=int(proof[k]==meta[k])
  proofs.append(proof)
  with np.load(target)as z:
   ids=z['ids'];refs=z['seeds'];ix=z['offsets']
   assert len(seeds)==len(refs)
  for i,seed in enumerate(seeds):
   a,b=raw[offsets[i]:offsets[i+1]],ids[ix[i]:ix[i+1]]
   both=len(np.intersect1d(a,b,assume_unique=True))
   jac=both/(len(a)+len(b)-both)if len(a)+len(b)>0 else 1.
   rows.append(dict(scene=sc,teacher=t,tag=tag,index=i,seed=seed,ref_seed=refs[i],seed_match=int(seed==refs[i]),n=len(a),ref_n=len(b),exact=int(np.array_equal(a,b)),jaccard=jac,ms=ms[i],cpu_ms=cpu[i],anchor_ms=anchor[i],propagate_ms=propagate[i],waves=int(layers[i]),blocked=int(blocked[i])))
 if not rows:return
 write('w10rays_'+tag,rows);write('w10proof_'+tag,proofs)
 summary=[]
 for t in TEACHERS+['all']:
  a=[r for r in rows if t=='all' or r['teacher']==t];p=[r for r in proofs if t=='all'or r['teacher']==t]
  if not a:continue
  stat=dict(teacher=t,tag=tag,n=len(a),exact=sum(q['exact']for q in a),seed_match=sum(q['seed_match']for q in a),graph_exact=sum(q['local_exact']and q['relay_exact']for q in p),mean_jaccard=np.mean([q['jaccard']for q in a]),median_jaccard=np.median([q['jaccard']for q in a]),median_ms=np.median([q['ms']for q in a]),p95_ms=np.percentile([q['ms']for q in a],95),cpu_ms=np.median([q['cpu_ms']for q in a]),setup_ms=np.median([q['loadMs']for q in p]))
  print(stat);summary.append(stat)
 write('w10bench_'+tag,summary)
if __name__=='__main__':
 if sys.argv[1]=='init':init()
 else:summarize(*sys.argv[1:4])
