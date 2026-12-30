from query import *
import pandas as pd
df=pd.read_csv(P/'replay.csv')
for r in df.itertuples():
 a=read(Y/f'events/{r.tag}_Radius.json')['out'][r.q]
 assert a['ids']==r.digest
 assert all(a[k]==getattr(r,k)for k in ['seed','n','waves','events','same','cross','touched','stop'])
d=df.groupby(['tag','q'])[['ms','pick_ms','total_ms']].median()
assert len(d)==360 and len(df)==2520
print('All seeds, members and counts matched.',len(df),'calls.',(df.total_ms>100).sum(),'over 100ms')
print(d.quantile([.5,.95,1.]))
print('Field setup',pd.read_csv(P/'loads.csv').ms.quantile([.5,.95,1.]))
