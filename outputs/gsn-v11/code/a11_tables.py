"""Join paired projections by scene, prompt and evaluation view. All inference is complete before reading these tables."""
from pathlib import Path
import csv,numpy as np
from table6 import read,write,group
from itertools import product
from collections import defaultdict
root=Path(__file__).resolve().parents[1];met=root/'metrics'
def key(r):return r['scene'],r['direction'],int(r['idx']),int(r['click']),int(r['src']),int(r['view'])
def index(rs):
 raw=[r for r in rs if r.get('teacher','sam1')=='sam1']
 out={key(r):r for r in raw};assert len(out)==len(raw)==761
 return out
n=root.parent/'gsn-v9/metrics';z=root.parent/'gsn-v10/metrics'
prior=read(met/'a11_control_views.csv')
a={}
for label,name in [('web9','WI'),('shared9','GWI'),('I9','I')]:
 a[label]=index(read(n/f'general9_{name}_views.csv'))
for name in ['P9','S9','F9','Graph','Gate','CA','CA8','CA5']:
 a[name]=index(r for r in prior if r['method']==name)
a['web10']=index(read(z/'g10_WZ_views.csv'))
pure=['F5fixed','F8fixed','fixed','U0fixed','W11fixed','F5adaptive','F8adaptive','adaptive','U0adaptive','W11adaptive',
      'F5twice','F8twice','twice','U0twice','W11twice','U0symmetric','W11symmetric']
for name in pure:
 a[name]=index(read(met/f'p11_{name}_views.csv'))
first=a['I9'];keys=list(first)
assert all(set(r)==set(keys)for r in a.values())
tracks=defaultdict(list);items=[]
order=['web9','I9','P9','S9','F9','Graph','Gate','CA','web10']
env={}
for sc in set(k[0] for k in keys):
 labels={r['env'] for r in read(root.parent/'gsn-joint'/f'eval/{sc}.csv')}
 assert len(labels)==1
 env[sc]=labels.pop()
for q in keys:
 r=first[q]
 assert all(s[q]['gt_px']==r['gt_px']for s in a.values())
 assert all(s[q]['x']==r['x'] and s[q]['y']==r['y'] for s in a.values())
 assert a['I9'][q]['sha256']==a['P9'][q]['sha256'] and a['web9'][q]['sha256']==a['shared9'][q]['sha256']
 assert len({a[x][q]['picked']for x in ['I9','P9','web9','shared9']})==1
 assert len({a[x][q]['picked']for x in ('S9','F9','Graph','Gate','CA','CA8','CA5','web10',*pure)})==1
 groups=list(group(dict(r,env=env[r['scene']])))
 for g in groups+['all_projections']:tracks[g].append(q)
 if r['source']=='True':tracks['all_clicks'].append(q)
 if 'all'in groups:tracks['same_seed' if a['web9'][q]['picked']==a['web10'][q]['picked']else'new_seed'].append(q)
 row={k:r[k]for k in ('scene','direction','idx','click','src','x','y','view','name','size','source')}
 row.update(old_seed=a['web9'][q]['picked'],new_seed=a['web10'][q]['picked'],**{k:s[q]['iou']for k,s in a.items()})
 row['delta']=float(row['web10'])-float(row['web9'])
 for i,j in zip(order,order[1:]):row[j+'_'+i]=float(row[j])-float(row[i])
 items.append(row)
output=[];checks=[]
for g,ks in tracks.items():
 row=dict(group=g,n=len(ks))
 for k,s in a.items():row[k]=float(np.mean([float(s[q]['iou'])for q in ks]))
 row['delta']=row['web10']-row['web9']
 row['changed_seed']=sum(a['web9'][q]['picked']!=a['web10'][q]['picked']for q in ks)
 for i,j in zip(order,order[1:]):row[j+'_'+i]=row[j]-row[i]
 output.append(row)
 for i,j in [*zip(order,order[1:]),('web9','web10'),('CA','CA5'),('CA','CA8'),('F5fixed','fixed'),('F5adaptive','adaptive'),('F5twice','twice'),('fixed','U0fixed'),('adaptive','U0adaptive'),('twice','U0twice'),('U0twice','W11twice'),('web10','W11twice'),('W11twice','W11symmetric'),('U0symmetric','W11symmetric'),('web10','W11symmetric')]:
  dd=np.array([float(a[j][q]['iou'])-float(a[i][q]['iou'])for q in ks])
  u=dict(group=g,before=i,after=j,n=len(dd),mean=dd.mean(),median=np.median(dd),wins=int((dd>1e-10).sum()),ties=int((np.abs(dd)<1e-10).sum()),losses=int((dd<-1e-10).sum()),lower='',upper='',env_n='')
  if g in ['all','small','large','B','five']:
   labels=np.array([q[0] if q[0]!='lounge' else 'room' for q in ks]);uniq=np.unique(labels)
   pairs=np.array([[dd[labels==v].sum(),(labels==v).sum()]for v in uniq])
   n=len(uniq);id=np.array(list(product(range(n),repeat=n)))
   s,m=pairs[id].sum(1).T
   u['lower'],u['upper']=np.quantile(s/m,[.025,.975]);u['env_n']=n
  checks.append(u)
assert next(r['n']for r in output if r['group']=='all')==43
write(met/'a11_summary.csv',output);write(met/'a11_paired.csv',items);write(met/'a11_steps.csv',checks)
for g in ['all','small','large','B','five','horse','garden','room','lounge','truck','bonsai','plate','handle','scan24','scan97','same_seed','new_seed','all_clicks']:
 if g not in tracks:continue
 r=next(y for y in output if y['group']==g)
 print(g,r['n'],r['changed_seed'],*['%.2f'%(100*r[k])for k in [*order,'CA8','CA5']])
