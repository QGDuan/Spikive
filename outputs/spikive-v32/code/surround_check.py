"""Compare on the previous V31 development panel. Include the exact released model, not just an approximate retrain."""
import json,hashlib
from pathlib import Path
import pandas as pd,numpy as np
T=Path(__file__).resolve().parents[1]
D=T/'surround'
def read(p):return json.loads(p.read_bytes())
C={(s,d["view"]):np.prod(d["size"]) for s,ds in read(T.parent/'spikive-v31/judge/cameras.json').items() for d in ds}
controls=[]
observed=[]
identical=n=0
for f in sorted((D/'models').glob('*.json')):
 s=f.stem
 model=read(f);ref=read(T/'runtimeC'/f.name)
 assert ref['source']==model['source'] and model['trace']['mismatch']==0
 assert model['trace']['proposal'].pop('scope')==0.0
 assert model['trace']==read(T/'refine/models'/f.name)['trace']
 m=ref['models']['V32C']
 w=model['models']['C']
 gap=max(abs(w[k]-x)for k,x in m.items()if type(x)==float)
 df=pd.read_csv(D/'old'/f'{s}.csv')
 hist=pd.read_csv(T/'reserveC/old'/f'{s}.csv')
 hist=hist[hist.arm=='radius_radius'].copy();hist['arm']='Released'
 hist['fp_frame']=[r.fp/C[s,r.view]for r in hist.itertuples()]
 observed.extend([df,hist])
 with np.load(D/'old'/f'{s}.npz')as fit,np.load(T/'reserveC/old'/f'{s}.npz')as rel:
    kept=np.all(fit['C']==rel['radius_radius'],1)
    identical+=kept.sum();n+=len(kept)
 for k,v in model['models'].items():
    controls.append(dict(scene=s,arm=k,beta=v['scope'],delta_control=gap,control_changed=int(sum(~kept)),grad_err=model['fit'][k]['grad_error']))
z=pd.DataFrame(controls);assert len(z)==28*5 and z.grad_err.max()<1.e-6
z.to_csv(D/'coefficients.csv',index=False)
a=pd.concat(observed).groupby(['scene','i','name','size','arm'])[['iou','precision','recall','fp_frame']].mean().reset_index()
assert a.groupby(['scene','i']).arm.nunique().min()==7
def avg(group,col):
 b=a if group=='all'else a[a['size']==group]
 return b.groupby(['arm','scene'])[col].mean().groupby('arm').mean()
scores=pd.DataFrame(dict(iou=avg('all','iou'),large=avg('large','recall'),small=avg('small','iou'),precision=avg('small','precision'),error=avg('small','fp_frame')))
lo=scores.loc[['V31C','Released']]
scores['accept']=((scores.drop(columns='error')>=lo.drop(columns='error').max()).all(axis=1))&(scores.error<=lo.error.min())
scores.to_csv(D/'compared.csv')
print('n points',n,'identical control',identical,'max coefficient drift',z.delta_control.max(),'grad',z.grad_err.max())
print(scores.round(5))
print(z.groupby('arm').beta.agg(['mean','min','max',lambda x:(x>0).sum()]))
print(a[a.name=='红盖小罐'].groupby('arm').iou.mean())

