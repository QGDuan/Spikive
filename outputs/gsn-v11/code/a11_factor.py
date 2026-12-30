"""SAM1-only factorization under the fixed V9 (I) receiver.

 d = dictionary/regrouping, t = temporal table,
 g=0 stored old links, g=1 rebuilt links (raw strengths), g=2 local SH smoothed.
 Average the 12 possible orderings with rebuilding before SH smoothing.
"""
from a11_tables import *
from itertools import permutations
records=read(met/'a11_factor_views.csv')
names={r['method']for r in records}
assert len(names)==12
banks={name:index(x for x in records if x['method']==name)for name in names}
for k,y in [('d0g0t0','F9'),('d1g2t1','Graph')]:
 for q in keys:
  assert all(banks[k][q][h]==a[y][q][h]for h in ['picked','iou','px','fp','fn','sha256','n'])
def tag(d,g,t):return f'd{d}g{g}t{t}'
paths=[p for p in permutations(['d','g','s','t']) if p.index('g')<p.index('s')]
assert len(paths)==12
out=[];effects=[]
for group,subset in tracks.items():
 values={key:np.array([float(s[j]['iou'])for j in subset])for key,s in banks.items()}
 mean={key:q.mean()for key,q in values.items()}
 row=dict(group=group,n=len(subset),**{k:mean[k]for k in sorted(mean)})
 dx=defaultdict(list)
 for path in paths:
  current=[0,0,0]
  for operation in path:
   prev=tag(*current)
   current[{'d':0,'g':1,'s':1,'t':2}[operation]]+=1
   nxt=tag(*current)
   dx[operation].append(values[nxt]-values[prev])
  assert current==[1,2,1]
 for op,k in [('d','dictionary'),('g','new_edges'),('s','local_SH'),('t','time_window')]:
  x=np.stack(dx[op])
  row[k]=x.mean()
  row[k+'_low']=x.mean(1).min();row[k+'_high']=x.mean(1).max()
 assert abs(sum(row[k]for k in ('dictionary','new_edges','local_SH','time_window'))-(mean['d1g2t1']-mean['d0g0t0']))<1.e-10
 out.append(row)
 if group=='all_projections':
  for i,q in enumerate(subset):
   r=first[q]
   row={k:r[k]for k in ('scene','name','direction','src','x','y','click','view','source','size')}
   row.update(**{k:np.mean(dx[op],axis=0)[i]for op,k in [('d','dictionary'),('g','new_edges'),('s','local_SH'),('t','time_window')]})
   effects.append(row)
write(met/'a11_factor_summary.csv',out)
write(met/'a11_factor_effects.csv',effects)
for r in out:
 if r['group']in ('all','small','large','horse','garden','truck','scan24','scan97','B','five'):
  print(r['group'],*[f"{100*r[k]:.4f}"for k in ('dictionary','new_edges','local_SH','time_window','new_edges_low','new_edges_high')])
