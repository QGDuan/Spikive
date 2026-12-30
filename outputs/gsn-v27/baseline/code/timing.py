"""Independent archive audit and process CPU summaries, without labels or object metadata."""
import sys
import replay as r
from replay import read,write,hd,B,np,ARMS,SCENES
batch=sys.argv[1]
assert batch in ('official','selfcheck')
folder=B/'metrics'/batch
env=read(folder/'environment.json');summary=read(folder/'summary.json')
assert env['warm']==3 and env['measured']==7 and len(env['affinity'])==1
assert env['local']=={p.name:hd(p) for p in [B/'code/replay.py',B/'code/f25.cjs']}
for path,digest in {**summary['logs'],**summary['archives']}.items():assert hd(B/path)==digest
def unpack(archive,n):
 with np.load(archive) as x:
  y={k:np.unpackbits(x[k+'_bits'],axis=1,bitorder='big') for k in ('touched','member','relay','fired')}
  assert all(not m[:,n:].any() for m in y.values())
  assert np.array_equal(y['relay'],y['fired'])
  assert np.all(y['touched']>=y['member']) and np.all(y['member']>=y['relay'])
  assert np.array_equal(y['fired'].sum(1),x['same']+x['cross']+(x['seeds']>=0))
  assert np.array_equal(y['member'].sum(1)-y['fired'].sum(1),x['terminal'])
  assert x['offsets'][0]==0 and x['offsets'][-1]==len(x['ids'])
  for q,seed in enumerate(x['seeds']):
   ids=x['ids'][x['offsets'][q]:x['offsets'][q+1]]
   assert np.array_equal(np.sort(ids),np.flatnonzero(y['member'][q]))
   assert seed<0 and len(ids)==0 or seed>=0 and ids[0]==seed and y['fired'][q,seed]
  return x['seeds'].tolist()
def overview(rows):
 assert len(rows)%7==0
 all_queries=[]
 for start in range(0,len(rows),7):
  group=rows[start:start+7]
  assert [z['round'] for z in group]==list(range(7))
  all_queries.append([np.median([z[k] for z in group]) for k in ('ms','cpu_ms','wall_ms')])
 p=np.percentile(all_queries,[50,95,100],axis=0)
 cpu=sum(z['cpu_ms'] for z in rows);wall=sum(z['wall_ms'] for z in rows)
 return dict(n=len(all_queries),pure_p50_p95_max=p[:,0].tolist(),process_cpu_p50_p95_max=p[:,1].tolist(),
             wrapper_p50_p95_max=p[:,2].tolist(),cpu_sum_ms=cpu,wall_sum_ms=wall,pct_one_logical_cpu=100*cpu/wall)
result=dict(batch=batch,cpu=env['processor'],affinity=env['affinity'],per_arm={},scene={})
observed={}
for arm in ARMS:
 rows=[]
 for s in SCENES:
  tag=f'{s}_sam2_{arm}'
  log=read(folder/(tag+'.json'))
  if batch=='official':
   seeds=unpack(B/f'predictions/{tag}.npz',log['n'])
   assert seeds==observed.setdefault(s,seeds)
  ordered=sorted([z for z in log['raw'] if z['round']>=0],key=lambda x:(x['q'],x['round']))
  assert len(ordered)==7*summary['by_scene'][s]
  one=overview(ordered);one['build_ms']=log['build_ms'];result['scene'][tag]=one
  rows.extend(ordered)
 data=overview(rows);assert data['n']==summary['clicks']
 np.testing.assert_allclose(data['pure_p50_p95_max'],summary['by_arm'][arm]['p50_p95_max']['ms'])
 result['per_arm'][arm]=data
write(folder/'timing.json',result);print(result['per_arm'])
