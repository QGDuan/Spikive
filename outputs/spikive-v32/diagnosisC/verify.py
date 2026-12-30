"""Read-only validation of the independent V32C replay."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
D=Path(__file__).resolve().parent;T=D.parent
def load(f):return json.loads(f.read_bytes())
def hd(f):return hashlib.sha256(f.read_bytes()).hexdigest()
lock=load(T/'lockC.json')
for name,v in lock['files'].items():
    if name.startswith('code/')or name=='refine/config.json':assert hd(T/name)==v
f=pd.read_csv(D/'curves.csv').set_index('scene')
assert len(f)==len(lock['runtime'])==28 and f.seeds.sum()==896
for s,r in f.iterrows():
    p=T/f'refine/models/{s}.json';q=T/f'runtimeC/{s}.json'
    assert hd(p)==r.archive==lock['archive'][s]and hd(q)==r.runtime==lock['runtime'][s]
    a=load(p);b=load(q)
    assert a['source']==b['source']and a['models']['V32C']==b['models']['V32C']
    m=b['models']['V32C']
    assert r.channel==m['angle'] and abs(r.span-m['span'])<1.e-11
    assert (r.inhibited+r.assisted)<=r.rows and r.mismatch==0
    if r.span==0:assert r.inhibited+r.assisted==0
assert (f.span.gt(0)==f.zero_gradient.lt(0)).all()
assert (f.span>0.).sum()==7
assert (f.credit_mean-1).abs().max()<1.e-9 and f.local_mean.abs().max()<1.e-9
assert f.channel.nunique()==1 and f.MiB.max()<=2910
assert f.loss_error.max()<1.e-7 and f.seed_error.max()<2.e-5 and f.center.max()<2.e-5
assert f.filter(like='diff_').max().max()<2.e-5
print('PASS |',f.channel.unique(),'positive',int((f.span>0).sum()),'negative gradient count',int((f.zero_gradient<0).sum()))
print(f[['seeds','rows','edges','launch','mismatch','inhibited','assisted']].sum().to_dict())
print(f[['center','seed_error','loss_error','MiB']].max().to_dict())
print(f.filter(like='diff_').max().to_dict())
print(f[['span','zero_gradient','teacher_shift']].agg(['min','mean','max']).to_string())
print(f.loc[['d_kitchen','d_Horse'],['rows','span','inhibited','assisted']].to_string())
