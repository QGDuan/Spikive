"""Label-dependent counterfactual summary. No imports of any model, no writes outside metrics."""
import pandas as pd, numpy as np, json
from pathlib import Path
T=Path(__file__).resolve().parents[1];M=T/'metrics'
p=pd.read_csv(T/'judge/points.csv').query("mode=='cross'")
t=p.pivot(index=['scene','i','size','name'],columns='arm',values='iou')
best=t[['V33Part','V33Middle','V33Whole']]
t['best_terminal']=best.max(axis=1)
t['deficit']=t.best_terminal-t.V33
assert len(t)==260 and t.deficit.min()>-1.e-10
res=[]
for group in ['all','large','medium','small','cap','body']:
 x=t.reset_index()
 if group!='all':x=x[x.name.str.contains('红盖小罐'+('盖'if group=='cap'else'身'))]if group in ('cap','body')else x[x['size']==group]
 z=x.groupby('scene')[['V33','best_terminal','W14','deficit']].mean().mean().to_dict()
 res.append(dict(scope=group,n=len(x),scenes=x.scene.nunique(),**z))
pd.DataFrame(res).to_csv(M/'ceiling.csv',index=False)
t.to_csv(M/'terminal.csv')
print(pd.DataFrame(res).round(5))
x=pd.read_csv(M/'correction.csv').query("source==0 & tag=='main'")
z=x.groupby(['version','i'])[['iou','precision','recall']].mean().groupby('version').mean()
z.to_csv(M/'correction-summary.csv')
print(z.round(4))

