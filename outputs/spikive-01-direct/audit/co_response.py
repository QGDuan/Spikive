"""No fitting, no state or address construction. Quantify within-view agreement of two SAM2 prompt protocols."""
from grid import *
def compare(s,ref,meta):
 extra=s.startswith('d_')
 file=E/f'with-mask/{s}/target.npz';assert digest(file)==ref[s]['target']
 with np.load(file,allow_pickle=False)as z:seeds=z['seeds']
 assert read(P/f'inputs/{s}.json')['rays']==digest(rays(s))
 with np.load(rays(s),allow_pickle=False)as z:xy=z['xy'];good=z['peak']>0
 ledger=(M/f'{s}.csv' if extra else E/f'with-mask/{s}/aligned.csv')
 tbl={(int(r['slot']),int(r['source_index'])):r for r in table(ledger)}
 rows=[]
 for k,c in enumerate(plan[s]):
  if not c['allow']:continue
  v=c['view'];W,H=c['size'];seen=good[k];ix=np.flatnonzero(seen)
  sampled=np.random.default_rng(130109+k).choice(ix,min(len(ix),4096),replace=False)
  indices=np.flatnonzero(seen[seeds]);src=seeds[indices]
  if len(indices)==0:continue
  x,y=xy[k].astype('i8').T
  maskfile=(L/f'obs/{s}/{v}.npz')if extra else(E/f'with-mask/{s}/aligned/{v}.npz')
  with np.load(maskfile,allow_pickle=False)as z:
   assert np.array_equal(z['rows'],indices)
   top=z['masks']
  if extra:
   token=np.array([int(tbl[k,i]['token']) for i in indices])
   top=top[np.arange(len(token)),token]
  labels=pack_rows(top,np.arange(len(src))[:,None],(x[sampled]+W*y[sampled])[None,:]).astype(bool)
  with np.load(root(s)/f'stim/sam2/{s}/{v}.npz',allow_pickle=False)as z:
   masks=z['signal'];w=int(z['w']);h=masks.shape[1]
   assert sha(masks)==meta[s,k]['signal_sha']
  u=(2*x+1)*w//(2*W);b=(2*y+1)*h//(2*H)
  def binary(i):return sample_rows(masks,np.arange(len(masks))[:,None],u[i][None,:],b[i][None,:]).astype('f4')
  voters=binary(src);nb=voters.sum(0);members=binary(sampled)
  score=(voters.T@members)/np.maximum(1,nb[:,None])
  assert 0<=score.min()<=score.max()<=1
  minus_self=src[:,None]!=sampled[None,:]
  known=minus_self&(nb[:,None]>0)
  pos=labels&known;neg=(~labels)&known
  rows.append(dict(scene=s,view=v,visible_prompts=len(src),no_positive_grid=int((nb==0).sum()),
     sampled_other=int(minus_self.sum()),known=int(known.sum()),positive=int(pos.sum()),negative=int(neg.sum()),
     positive_support=float(score[pos].sum(dtype='f8')),negative_support=float(score[neg].sum(dtype='f8')),
     positive_zero=int(((score==0)&pos).sum()),negative_full=int(((score==1)&neg).sum())))
 return rows
if __name__=='__main__':
 ref={r['scene']:r for r in table(A/'inputs.csv')}
 meta={(r['scene'],int(r['slot'])):r for r in table(A/'grid.csv')}
 rows=[]
 for s in sorted(plan):rows+=compare(s,ref,meta)
 total={k:sum(r[k]for r in rows)for k in rows[0]if k not in ('view','scene')}
 assert total['visible_prompts']==7425
 total['mean_if_positive']=total['positive_support']/total['positive']
 total['mean_if_negative']=total['negative_support']/total['negative']
 total['fraction_positive_zero']=total['positive_zero']/total['positive']
 total['fraction_negative_full']=total['negative_full']/total['negative']
 save('co_response.csv',rows)
 (A/'co_response.json').write_text(json.dumps(total,indent=2)+'\n')
 print(total)
