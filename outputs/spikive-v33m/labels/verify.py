"""Independent CPU label replay with raw per-pixel packed official masks. No test annotations."""
from common import *
from concurrent.futures import ProcessPoolExecutor
plan=read(M/'plan.json')['scenes']
def rows(path):
 with Path(path).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
held=rows(M.parent/'judge/held_image_hashes.csv')
held_rgb={a['rgb']for a in held};held_sha={a['image_sha']for a in held}
def validate(s):
 f=L/f'{s}.npz';deadline=time.monotonic()+120
 while not f.exists() and time.monotonic()<deadline:time.sleep(1.)
 meta=read(f'{s}.json')
 assert hd(f)==meta['labels'] and hd(address(s))==meta['address'] and hd('generate.py')==meta['implementation']
 with np.load(f)as z:seeds,yes,den,rank,order,views=[z[k]for k in ['seeds','yes','den','rank','order','views']]
 assert seeds.tolist()==[a['seed']for a in read(T/f'learn/models/{s}.json')['trace']['starts']]
 assert not (yes>den[:,None]).any()
 with np.load(address(s))as z:
  xy=z['xy'];peaks=z['peak'];assert np.array_equal(z['views'],views)
 vmap={a['view']:a for a in meta['photos']};table={(int(a['slot']),int(a['source_index'])):a for a in rows(f'{s}.csv')}
 seen=np.zeros_like(den);rec=np.zeros_like(yes)
 violated=0;items=[]
 assert len(vmap)==sum(c['allow']for c in plan[s])
 for t,c in enumerate(plan[s]):
  view=c['view'];w,h=c['size']
  assert view==int(views[t])
  if not c['allow']:
   assert view not in vmap and (rank[:,t]==-1).all()
   continue
  p=vmap[view];assert c['rgb']==p['rgb'] and p['rgb']not in held_rgb and hd(c['source'])not in held_sha
  file=L/f'obs/{s}/{view}.npz';assert hd(file)==p['sha']
  with np.load(file)as src:
   rp=src['rows'];data=src['masks']
   assert src['size'].tolist()==[w,h]
  ok=peaks[t]>0;assert np.array_equal(np.flatnonzero(ok[seeds]),rp)
  assert np.array_equal(np.flatnonzero(rank[:,t]>=0),rp)
  pix=xy[t,:,0].astype('i8')+xy[t,:,1].astype('i8')*w;pix[~ok]=0
  maxp=np.zeros(w*h,'f4');np.maximum.at(maxp,pix,peaks[t])
  seen[rp]+=ok
  for r,bits in zip(rp,data,strict=True):
   a=table[t,r];x,y=int(a['x']),int(a['y']);idx=int(seeds[r]);assert idx==int(a['seed']) and [x,y]==xy[t,idx].tolist()
   assert a['packed']==sha(bits)
   mask=np.unpackbits(bits,axis=1,count=w*h)
   area=mask.sum(1)
   ids=area.argsort(kind='stable')
   assert np.array_equal(ids,order[r,t])
   assert int(a['rank'])==int(rank[r,t]) and int(a['token'])==int(ids[rank[r,t]])
   choice=list(ids)+[int(a['token'])]
   assert mask[choice,y*w+x].tolist()==[int(a[f'hit_{i}'])for i in range(4)]
   assert area[choice].tolist()==[int(a[f'area_{i}'])for i in range(4)]
   assert a[f"score_{a['rank']}"]==a['score_3'] and max(float(a[f'score_{i}'])for i in range(3))==float(a['score_3'])
   residual01=int((mask[ids[0]]>mask[ids[1]]).sum());residual12=int((mask[ids[1]]>mask[ids[2]]).sum())
   masked=mask[:,pix];masked[:,~ok]=0
   rec[r]+=masked[choice]
   observed=float(peaks[t,idx]);competitor=float(maxp[pix[idx]])
   items.append(dict(scene=s,slot=t,view=view,source_index=int(r),strength=observed,peer=competitor,occlusion_witness=int(competitor>observed),hit=int(a['hit_3']),top=int(a['rank']),leak01=residual01,leak12=residual12,nested=int(residual01+residual12==0)))
 assert len(items)==meta['prompts']==len(table)
 assert np.array_equal(seen,den) and np.array_equal(rec,yes),s
 repeated=den>=2;top=yes[:,3,:]
 counts=np.stack([(rank==k).sum(1)for k in range(3)])
 row=dict(scene=s,used=len(vmap),sources=len(seeds),prompts=len(items),known=int((den>0).sum()),entries=den.size,
     repeated=int(repeated.sum()),disagree=int(((top>0)&(top<den)).sum()),ambiguous=int(((top>0)&repeated).sum()),
     none=int((den.max(1)==0).sum()),empty_top=int((top.max(1)==0).sum()),mixed_rank=int(((counts>0).sum(0)>1).sum()),
     nested=sum(a['nested']for a in items),overpowered=sum(a['occlusion_witness']for a in items),
     **{f'hit_{j}':meta['hits'][j]for j in range(4)},**{f'rank_{j}':int(counts[j].sum()) for j in range(3)})
 print('PASS',s,len(items),row['none'],row['empty_top'],flush=True)
 return row,items
if __name__=='__main__':
 chosen=sys.argv[1:] or list(plan)
 with ProcessPoolExecutor(3)as pool:records=list(pool.map(validate,chosen))
 if len(chosen)==28:
  stats=[a for a,b in records];points=[a for b,p in records for a in p]
  summary={k:sum(a[k]for a in stats)for k in stats[0]if k!='scene'}
  summary['excluded']=420-summary['used'];summary['pictures']=len(held)
  for i in range(2):
   group=[a for a in points if a['occlusion_witness']==i]
   summary[f'group{i}']=[len(group),sum(a['hit']for a in group)]
  writecsv('checked.csv',stats);writecsv('prompt_diagnostics.csv',points)
  write('summary.json',summary)
  print(summary,flush=True)
