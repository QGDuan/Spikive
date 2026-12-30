"""Freeze the 59 source clicks before opening any new predictions. Replay the two released baselines."""
from inputs import *
def plan():
 live=read(V/'qa/selection.json')['selected'];ids=fixed()
 group={};count=0;num=0
 for s,k in names.items():
  tag='d_'+s;arm='v34'if tag in live else 'v33';table=[r for r in ids if r['scene']==k]
  assert all(r['extension_34']==s and r['active']==arm for r in table)
  keep=sorted(set(int(r['q'])for r in table))
  cur=V/'current'/tag;old=V/'current'/k
  doc=read(cur/'sam2.json');oq=read(old/'sam2.json');assert doc['teacher']==oq['teacher']=='sam2'
  comp=read(X/'light'/s/'done.json')['models'];assert doc['ply_sha']==comp[arm]and oq['ply_sha']==comp['core']
  rays=read(X/f'rays/{s}.json');cam=get(s)
  hist=read(X/'pred'/arm/s/'lock.json')
  assert hd(X/f'rays/{s}.json')==hist['ref'] and len(rays)==len(hist['old'])==len(hist['new'])
  subset=[rays[q] for q in keep]
  cut=HERE/'frozen';save(cut/f'rays/{s}.json',subset)
  save(cut/f'cameras/{s}.json',{i:cam[i]for i in set(z['src']for z in subset)})
  def cast(c,mode):return node(V/'code/pixel.cjs',cut,s,c,mode)
  a=cast(old,'core');b=cast(cur,'new')
  assert len(a)==len(b)==len(subset)
  recs=[]
  for r,src,hit in zip(subset,a,b):
   q=r['q'];v=r['src'];i=int(hit[0])
   assert src[0]==hist['old'][q][0]==r['old'] and i==hist['new'][q][0]
   assert cam[v]['mode']!='sim3'
   for row in table:
    if int(row['q'])!=q:continue
    tv=int(row['view']);assert v==int(row['src'])and tv!=v and cam[tv]['mode']!='sim3'
    assert r['x0']==int(row['x_34']) and r['y0']==int(row['y_34'])
    assert abs(r['x']-float(row['newx_34']))<1e-9 and abs(r['y']-float(row['newy_34']))<1e-9
   recs.append(dict(q=q,src=v,x=r['x'],y=r['y'],x_old=r['x0'],y_old=r['y0'],original_id=r['old'],hit=i,mass=hit[1]))
  inp=HERE/'inputs'/f'{s}.json'
  save(inp,dict(tag=tag,core=k,arm=arm,n=doc['n'],geometry=doc['geometry_sha'],old_ply=oq['ply_sha'],active_ply=doc['ply_sha'],queries=recs))
  group[s]=hd(inp);count+=len(keep);num+=len(table)
  print(s,arm,len(keep),len(table),sum(r['hit']<0 for r in recs),'missed',flush=True)
 assert count==59 and num==134
 hashes=[V/'metrics/matched_transfers.csv',V/'metrics/matched_summary.csv',V/'qa/selection.json',V/'code/aggregate34.py',V/'code/pairs.py',V/'code/paired_eval.py',V/'code/pixel.cjs',V/'ray/worker29.js',HERE/'shipped.cjs',J/'legacy/live33/masks.npz',J/'references/selected.npz']
 save(HERE/'cohort.json',dict(registered=count,views=num,input_sha=group,hashes={str(p):hd(p)for p in hashes}))
def bitset(q):return np.frombuffer(base64.b64decode(q.pop('bits')),'u1')
def replay(s):
 src=selected(s);k=src['core'];tag=src['tag'];arm=src['arm'];n=src['n']
 f=T/'replay'/s;f.mkdir(parents=True,exist_ok=True)
 rows0=src['queries'];keep=[r['q'] for r in rows0]
 def run(mode,scene,ids):return node(HERE/'shipped.cjs',mode,scene,input=list(zip(keep,ids)))
 originals=run('core',k,[r['original_id']for r in rows0])
 active=V/'current'/tag
 project=np.fromfile(active/'surface.i32','<i4');source=np.fromfile(active/'seed_w14.i32','<i4')
 assert len(project)==n and len(source)==n
 candidates=run('active',tag,[int(source[r['hit']])if r['hit']>=0 else -1 for r in rows0])
 lk=X/'pred'/arm/s;prior=read(lk/'lock.json')
 assert hd(lk/'masks.npz')==prior['pred']
 e={v['q']:v for v in prior['events']if v['method']=='W14'}
 packed={}
 with np.load(J/'legacy/live33/masks.npz')as a,np.load(lk/'masks.npz')as b:
  for r,old,new in zip(rows0,originals['events'],candidates['events']):
   q=r['q'];h=r['hit'];assert q==old['q']==new['q']
   original=bitset(old)
   assert np.array_equal(original,a[k+'_W14'][q])
   assert e[q]['seed']==new['seed'] and e[q]['hit']==h
   dest=np.unpackbits(bitset(new),count=candidates['n'])[project] if h>=0 else np.zeros(n,'u1')
   if h>=0:dest[h]=1
   current=np.packbits(dest)
   assert np.array_equal(current,b['W14_'+str(q)]),(s,q,new['seed'],e[q])
   packed[f'core_{q}']=original;packed[f'active_{q}']=current
   new.update(hit=h,expanded=sha(current),fired_expanded=int(dest.sum()))
 savez(f/'members.npz',**packed)
 save(HERE/f'replay/{s}.json',dict(inputs=hd(HERE/f'inputs/{s}.json'),preds=hd(f/'members.npz'),core=originals,active=candidates))
 print(s,len(keep),'matched both archived member sets',flush=True)
if __name__=='__main__':
 if 'replay'not in sys.argv:plan()
 if 'freeze'not in sys.argv:
  for s in names:replay(s)
