"""Descriptive statistics for real co-visible prefixes. No target label or threshold selection."""
import pandas as pd,numpy as np
from pathlib import Path
T=Path(__file__).resolve().parent
def corr(x,y):
    x=x-x.mean();y=y-y.mean()
    return float(x@y)/max(1.e-18,np.sqrt((x@x)*(y@y)))
def residual(x,features):
    f=np.column_stack([np.ones(len(x)),*features])
    return x-f@np.linalg.lstsq(f,x,rcond=None)[0]
def collect(f):
    s=f.name.split('.')[0];r=pd.read_csv(f)
    both=r.neutral.gt(0)&r.o_neutral.gt(0)
    strict=r.n.gt(0)&r.o_n.gt(0)
    history=r.history.gt(0)&r.o_history.gt(0)&r['last'].gt(0)&r.o_last.gt(0)
    all_keep=r.tick>0
    result=[]
    for phase,where in [('all',all_keep),('first',r.tick==1),('2to4',r.tick.between(2,4)),('late',r.tick>=5),('history',history)]:
        for key in ('query','own','outward','cross','local_gap','strict_gap','d_edge','direct','aff','remote','agree','src','start','late','earlyEdge','lateEdge'):
            if key in ['start','late','earlyEdge','lateEdge']and phase!='history':continue
            keep=where.copy()
            if key=='strict_gap':keep&=strict
            if key in ['d_edge','direct','aff','remote','agree','src']:keep&=both
            if keep.sum()<30:continue
            a=r.loc[keep,key].values;b=r.loc[keep,'o_'+key].values
            ref=r.loc[keep,'query'].values;alt=r.loc[keep,'o_query'].values
            ca=residual(a,[ref]);cb=residual(b,[alt])
            result.append(dict(scene=s,phase=phase,key=key,n=len(a),support=float(len(a)/where.sum()),mean=a.mean(),sd=a.std(),cor=corr(a,b),
              partial=(corr(ca,cb)if key!='query'else np.nan),sign_match=((a*b)>0).mean()))
    x=r[history];k=[]
    for a,b in [('start','late'),('earlyEdge','lateEdge')]:
        k.append(dict(scene=s,n=len(x),signal=a,same_corr=corr(x[a].values,x[b].values),
         avg_age_corr=corr(x[a].values,x['o_'+b].values),late_delta=(x[b]-x[a]).mean(),
         cross_diff_corr=corr((x[b]-x[a]).values,(x['o_'+b]-x['o_'+a]).values),
         agreement=((x[a]*x[b])>0).mean()))
    return result,k
paths=sorted((T/'work').glob('*.csv.gz'));assert len(paths)==28
rows=[];times=[]
for path in paths:
 a,b=collect(path);rows.extend(a);times.extend(b)
raw=pd.DataFrame(rows);raw.to_csv(T/'gradients-by-scene.csv',index=False)
summary=raw.groupby(['phase','key'])[['cor','partial','sign_match','support','mean','sd']].mean()
summary['n']=raw.groupby(['phase','key']).n.sum()
summary.to_csv(T/'gradients.csv')
tm=pd.DataFrame(times);tm.to_csv(T/'history.csv',index=False)
print(summary.loc['all'].round(4).to_string());print(summary.loc['history'].round(4).to_string())
print(tm.groupby('signal').mean(numeric_only=True).round(4).to_string())
print(summary['cor'].unstack().T.round(3).to_string())

