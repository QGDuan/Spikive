"""Read only the locked model + runtime files. Counts refer to predictions, never the held evaluation."""
from pathlib import Path
import pandas as pd,json,hashlib
D=Path(__file__).resolve().parent;T=D.parent
load=lambda f:json.loads(f.read_bytes())
hashfile=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
lock=load(T/'lockC.json')
assert lock['release']=='V32C'and lock['mask']is False
data=[]
for s,h in sorted(lock['archive'].items()):
    p=T/f'refine/models/{s}.json';q=T/f'runtimeC/{s}.json'
    assert hashfile(p)==h and hashfile(q)==lock['runtime'][s]
    cfg=load(p);run=load(q)
    assert run['models']['V32C']==cfg['models']['V32C']and run['source']==cfg['source']
    for k,m in cfg['models'].items():
        f=cfg['fit'][k]['design']
        assert m['angle']==f['angle']=='radius'and m['law']==f['law']=='negative'
        data.append(dict(scene=s,arm=k,share=f['share'],balance=f['balance'],direct_target=f['scale'],**m))
d=pd.DataFrame(data)
assert len(d)==112
d.to_csv(D/'coefficients.csv',index=False)
y=d[d.arm=='V32C'].set_index('scene')
print(d.groupby('arm').span.agg(['min','mean','max',lambda s:(s>0.).sum()]))
print(y[['span','crossW','crossB','surface','context']].agg(['mean','min','max',lambda s:(s>0.).sum()]))
print('zero:',y.index[y.span==0].tolist())
print('positive:',y.index[y.span>0].tolist())
u=d[d.arm=='V32C_LocalOff'].set_index('scene')
delta=y[['b','pair','context','crossB','crossW','surface']]-u[['b','pair','context','crossB','crossW','surface']]
print('no-direct-term scenes with changed base coefficients:',int((delta[y.span==0].abs().max(1)>1.e-6).sum()))

