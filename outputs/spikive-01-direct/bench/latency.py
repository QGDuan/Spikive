"""First pass and warm latency over the same 465 clicks. Round 3 denotes a paired mean."""
import pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(root/'speed.csv')
assert len(d)==5580
rows=[]
for t in (0,1,2,3):
    for a,z in d[d['round']==t if t<3 else d['round']>0].groupby('arm'):
        r=z if t<3 else z.groupby(['batch','scene','i'])[['ms','cpu_ms','query_ms','propagate_ms']].mean()
        assert len(r)==465
        rows.append([a,t,len(r),*r.ms.quantile([.5,.95,.99]),(r.ms>100).sum(),
                     r.cpu_ms.median(),r.query_ms.median(),r.propagate_ms.median()])
q=pd.DataFrame(rows,columns=['arm','round','n','p50','p95','p99','over100','cpu_p50','q_p50','prop_p50'])
q.to_csv(root/'latency.csv',index=False)
print(q[q['round'].isin([0,3])].round(3).to_string(index=False))
