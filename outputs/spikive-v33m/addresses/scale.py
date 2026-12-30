"""Post-hoc stratification by training teacher support, for diagnosis only."""
from audit import *
def split(s):
 with np.load(L.parent/f'prefix/{s}.npz')as z:row=z['source_index'];dst=z['idx']
 with np.load(L/f'{s}.npz')as z:seeds=z['seeds'];views=z['views'];rank=z['rank'];order=z['order']
 xy,obs=addresses(s,views)
 assert sha(obs)==read(M/f'{s}.json')['grid']
 with open(M/f'{s}.csv',encoding='utf-8-sig')as f:area={(int(a['slot']),int(a['source_index'])):int(a['area_3']) for a in csv.DictReader(f)}
 out=[]
 for i,c in enumerate(plan[s]):
  if not c['allow']:continue
  v=c['view'];w,h=c['size']
  with np.load(L/f'obs/{s}/{v}.npz') as z:rs=z['rows'];pack=z['masks']
  for j,r in enumerate(rs):
   seed=seeds[r];q=obs[seed,i]
   p=dst[(row==r)&(obs[dst,i]>=0)]
   ind=xy[i,p].astype('i8');pix=ind[:,0]+w*ind[:,1]
   accepted=np.unpackbits(pack[j,order[r,i,rank[r,i]]],count=w*h)
   assert accepted.sum()==area[i,r]
   frac=area[i,r]/(w*h)
   tag='small'if frac<.01 else 'medium'if frac<.05 else 'large'
   flags=accepted[pix];same=obs[p,i]==q
   g=np.unique(obs[p,i],return_inverse=True)[1];f=np.bincount(g,flags);b=np.bincount(g)-f
   err=int(np.minimum(f,b).sum())
   source=int(accepted[xy[i,seed,1].item()*w+xy[i,seed,0].item()])
   out.append(dict(scene=s,view=v,source_index=int(r),group=tag,views=1,source_hit=source,votes=len(p),positive=int(flags.sum()),same=int(same.sum()),disagree=int((same&(flags!=source)).sum()),irreducible=err,ambiguous=int(((f>0)&(b>0))[g].sum())))
 return out
if __name__=='__main__':
 with ProcessPoolExecutor(4)as pool:table=[a for batch in pool.map(split,plan)for a in batch]
 writecsv('scale_views.csv',table)
 num=['views','source_hit','votes','positive','same','disagree','irreducible','ambiguous']
 rows=[]
 for tag in ('small','medium','large'):
  d={k:sum(r[k]for r in table if r['group']==tag)for k in num}
  rows.append(dict(group=tag,**d,collision=d['same']/d['votes'],opposite_given_collision=d['disagree']/d['same'],error_floor=d['irreducible']/d['votes']))
 assert sum(d['votes']for d in rows)==2032018 and sum(d['irreducible']for d in rows)==63590
 writecsv('scale.csv',rows);print(rows)
