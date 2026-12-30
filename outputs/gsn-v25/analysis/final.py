"""Check both locked cohorts independently. Rebuild equal-scene statistics from integer pixel counts."""
import json,hashlib,sys
from pathlib import Path
import pandas as pd, numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code'))
from lock import verify,sha
verify()
for rel in ['retrospective/metrics/plan.json','retrospective/metrics/predictions.json','metrics/predictions.json','extra/metrics/plan.json','extra/metrics/predictions.json','replica/metrics/plan.json','replica/metrics/cohort.json','replica/metrics/predictions.json']:
 for f,h in json.loads((R/rel).read_text())['sha'].items():assert sha((R/f).read_bytes())==h,f
def calc(q):
 # Each physical target carries the four correlated encoder observations.
 cl=q.groupby(['scene','teacher','idx','q','method']).score.mean().groupby(['scene','teacher','idx','method']).mean()
 return cl.groupby(['scene','teacher','method']).mean().groupby(['method']).mean()
summary=[];checks=[];interval=[]
for key,p,na,nv,main in [('main','judge',264,596,'F25'),('wide','judge/wide',264,200,'F25'),('replica','replica/judge',184,348,'Joint25')]:
 d=R/p;raw=pd.read_csv(d/'views.csv');table=pd.read_csv(d/'summary.csv')
 if key!='replica':
  for sub,new in [('heat','Heat25'),('retrospective','Joint25')]:
   other=R/'judge'/sub/key;u=pd.read_csv(other/'views.csv');v=pd.read_csv(other/'summary.csv')
   raw=pd.concat([raw,u[u.method==new]],ignore_index=True)
   table=pd.concat([table,v[v.method==new]],ignore_index=True)
 for arm,rows in raw.groupby('method'):
  assert (rows.source==1).sum()==na and (rows.source==0).sum()==nv
  assert (rows.groupby(['scene','teacher','q']).ids.nunique()==1).all()
  assert (rows.groupby(['scene','teacher','q']).seed.nunique()==1).all()
 assert np.array_equal((raw.intersection+raw.fp+raw.fn).values,raw.union.values)
 raw['score']=raw.intersection/raw.union.clip(lower=1)
 assert np.allclose(raw.score,raw.iou,atol=1e-14)
 for scope,keep in [('inside',raw.source==0),('source',raw.source==1),('strict',(raw.source==0)&(raw.strict==1))]:
  block=raw.loc[keep]
  if not len(block):continue
  values=calc(block)
  for method,v in values.items():
   q=table.query('teacher=="all" and subset=="all" and scene=="all" and method==@method and scope==@scope')
   assert len(q)==1 and abs(q.iou.iloc[0]-v)<1e-10,(key,method,scope,v,q.iou)
  checks.append(dict(group=key,scope=scope,n=len(block)//len(values),methods=len(values),ids_fixed=True,pixels_verified=True,macro_verified=True))
  if scope!='inside':continue
  wide=block.groupby(['scene','idx','method']).score.mean().unstack()
  rng=np.random.default_rng(250124)
  for arm,ctrl in [(main,'F24'),(main,'U14'),('F25','F24')]+([('Joint25','F25')]if key=='replica' else []):
   if any(x['group']==key and x['arm']==arm and x['control']==ctrl for x in interval):continue
   delta=wide[arm]-wide[ctrl]
   draws=[]
   for s,diffs in delta.groupby(level=0):
    z=diffs.to_numpy();draws.append(rng.choice(z,(10000,len(z))).mean(1))
   low,high=np.quantile(np.mean(draws,0),[.025,.975])
   est=delta.groupby(level=0).mean().mean()
   assert abs(est-values[arm]+values[ctrl])<1.e-10
   interval.append(dict(group=key,arm=arm,control=ctrl,n_targets=len(delta),wins=(delta>0).sum(),ties=(delta==0).sum(),losses=(delta<0).sum(),delta=est,low=low,high=high))
 keep=table.query("teacher=='all' and subset=='all' and (scope=='inside' or scene=='all') or scene=='all' and scope=='inside' and (teacher=='all' or subset=='all')")
 summary.append(keep.assign(cohort=key))
pd.concat(summary).to_csv(R/'metrics/results.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(checks).to_csv(R/'metrics/score_checks.csv',index=False)
z=pd.DataFrame(interval);z.to_csv(R/'metrics/interval.csv',index=False);print(z.round(5).to_string(index=False))
