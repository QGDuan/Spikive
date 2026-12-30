"""Document displacement in paired replays. Every address counted once per stimulus and layer."""
from pathlib import Path
import pandas as pd,numpy as np
T=Path(__file__).resolve().parent
cols='scene arm source level change model_sha history peak_mib left_only right_only common earlier later same_tick sum_abs_shift'.split()
arr=[]
for p in sorted((T/'paired').glob('*.csv')):
    a=pd.read_csv(p)
    b=pd.read_csv(T/'cascade'/p.name)
    c=a[(a.arm!='V33')&(a.level!='whole')].assign(change='retrain')
    c=c.rename(columns=dict(reported_history='cold_history'))
    c['history']=c.cold_history
    assert len(b)==256 and len(c)==128
    assert b.model_sha.eq(a.model_sha.iloc[0]).all()
    arr.extend([b[cols],c[cols]])
x=pd.concat(arr,ignore_index=True)
assert len(x)==28*32*2*2*3 and len(x.drop_duplicates(['scene','source','level','arm','change']))==len(x)
x['N']=(x.common+x.left_only-1)
assert x.groupby(['scene','source','level']).N.nunique().eq(1).all()
x['common']-=1
assert x.common.eq(x.earlier+x.later+x.same_tick-1).all()
x['loss_case']=x.left_only.gt(0)
x['gain_case']=x.right_only.gt(0)
x['unchanged']=(x.left_only+x.right_only).eq(0)
x['n']=1
counts='left_only right_only common earlier later sum_abs_shift history loss_case gain_case unchanged n'.split()
s=x.groupby(['scene','arm','level','change'])[counts].sum()
s['N']=s.left_only+s.common
s['U']=s.N+s.right_only
s['loss']=s.left_only/s.N
s['gain']=s.right_only/s.N
s['net']=s.gain-s.loss
s['churn']=(s.left_only+s.right_only)/s.U
s['time_shift']=(s.earlier+s.later)/s.common
s['ticks']=s.sum_abs_shift/s.common
s['abs_count_per_start']=s.N/s.n
assert not s.isna().any().any()
s.to_csv(T/'marginal-scenes.csv')
g=s.groupby(['arm','level','change'])
d=g[counts].sum().join(g[['loss','gain','net','churn','time_shift','ticks','abs_count_per_start']].mean())
assert np.max(abs(d.xs('retrain',level='change').churn-pd.read_csv(T/'paired-macro.csv').set_index(['arm','level']).changed))<1.e-12
d.to_csv(T/'marginal-summary.csv')
print('address counts pooled, ratios averaged by scene')
print(d[['left_only','right_only','loss_case','gain_case','unchanged','loss','gain','net','churn','time_shift','ticks']].round(5).to_string())

