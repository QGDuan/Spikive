from paths import *
prev=O/'gsn-v25'
def compare(pair):
 s,t=pair;tag=f'{s}_{t}'
 x,f,z,m=inputs(s,t)
 row=dict(tag=tag,feature=sha(f),xyz=sha(x),shape=sha(z),n=len(x))
 for variant in ['native','refit']:
  new=M/variant;old=prev/'models'/variant
  p=Path('adj')/(t if variant=='native' else '')/(s+'.adj')
  row[variant+'_graph']=sha((new/p).read_bytes())
  assert row[variant+'_graph']==sha((old/p).read_bytes())
  for d,key in [('time12','w'),('end14','sphere')]:
   path=f'{d}/{tag}.json';item=read(new/path)
   assert item[key]==read(old/path)[key],(tag,d)
   row[variant+'_'+d]=item[key]
  with np.load(new/f'links/{tag}.npz')as q,np.load(old/f'links/{tag}.npz')as r:
   assert set(q.files)==set(r.files)
   for k in q.files:assert np.array_equal(q[k],r[k]),(variant,tag,k)
   row[variant+'_links']={k:sha(q[k])for k in q.files}
 assert read(M/f'receiver/{tag}.json')['w']==read(prev/f'models/receiver/{tag}.json')['w']
 with np.load(M/f'own/{tag}.npz')as q,np.load(prev/f'models/own/{tag}.npz')as r:
  assert set(q.files)==set(r.files)
  for k in q.files:assert np.array_equal(q[k],r[k]),(tag,k)
  row['own_links']={k:sha(q[k])for k in q.files}
 return row
if __name__=='__main__':
 assert (R/'ref24/code/core.cjs').read_bytes()==(prev/'ref24/code/core.cjs').read_bytes()
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(4)as p:rows=list(p.map(compare,TAGS))
 assert len(set(i['feature']for i in rows))==32
 write(R/'metrics/refit_check.json',rows)
 print('Matched',len(rows),'native and legacy fields')
