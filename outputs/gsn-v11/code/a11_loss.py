"""Partition the shortfall from perfect IoU using nested upper bounds. Descriptive, not a retraining estimate."""
from collections import defaultdict
import numpy as np
from statistics import mean
from pathlib import Path
from table6 import read,write,group
met=Path(__file__).resolve().parents[1]/'metrics'
def K(r):return tuple(r[k]for k in ('scene','idx','direction','click','view','src'))
def index(rows):
 d={K(r):r for r in rows if r.get('teacher','sam1')=='sam1'}
 assert len(d)==761
 return d
def run():
 q=index(read(met/'a11_reach.csv'))
 rows=[];by=defaultdict(list)
 scores=['iou','recall','precision','alpha','blank','topology','local_angle','seed_floor','pulse','spill','err']
 for mode,cols in [('W11twice',['directed','edge','seed']),('W11symmetric',['symmetric','bothEdge','bothSeed'])]:
  cand=index(read(met/f'p11_{mode}_views.csv'))
  proof=read(met/f'p11_{mode}_proof.csv')
  verify={r['sc']:r for r in proof if r['teacher']=='sam1'}
  for r in read(met/'a11_reach_meta.csv'):
   z=verify[r['scene']]
   assert z['sha']==r['field'] and z['adjSha']==r['adj'] and float(z['threshold'])==float(r['threshold'])and float(z['low'])==float(r['lower'])
  for key,i in q.items():
   w=cand[key]
   for a in ('picked','gt_px','source','x','y','name','size'):assert i[a]==w[a]
   assert int(w['n'])<=int(i[cols[2]+'_n'])
   vis,F,R,J,P=map(float,[i['coverage'],w['fp'],w['recall'],w['iou'],w['precision']])
   G,B,C=[float(i[k+'_ceiling'])for k in cols]
   assert abs(J-R/(1+F/int(w['gt_px'])))<1.e-12
   loss=np.array([1-vis,vis-G,G-B,B-C,C-R,R-J])
   assert loss.min()>-1e-12 and abs(loss.sum()+J-1)<1.e-12
   rec={k:w[k]for k in ('scene','name','direction','idx','click','src','x','y','view','picked','source','size','n','gt_px','fp','fn')}
   rec.update(mode=mode,**dict(zip(scores,[J,R,P,vis,*loss,1-J])))
   rows.append(rec)
   for g in list(group(dict(w,env='NA')))+['all_projections']:by[mode,g].append(rec)
   if w['source']=='True':by[mode,'all_clicks'].append(rec)
 out=[]
 for (mode,g),rs in by.items():
  if g!='NA':
   d=dict(mode=mode,group=g,n=len(rs))
   d.update({k:mean(r[k]for r in rs)for k in scores})
   out.append(d)
 write(met/'a11_loss.csv',out)
 write(met/'a11_chain.csv',rows)
if __name__=='__main__':run()
