"""Re-read only. All 260 ever seen points are explicitly marked retrospective for S."""
import numpy as np,pandas as pd,json
from pathlib import Path
T=Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_text())
data=pd.read_csv(T/'judge/points.csv').query("mode=='cross'").set_index(['scene','i','arm'])
rows=[]
for p in sorted((T/'supplement/replay').glob('*.json')):
 f=load(T/f'predictions/{p.name}')
 events={(r['method'],r['q']):r for r in f['events']}
 for r in load(p):
    k='V33'+r['selected'].title();s=r['scene'];i=r['q']
    assert events[k,i]['sha']==r['sha']
    d=data.loc[s,i,k]
    assert d.used_seed==r['seed']
    rows.append(dict(scene=s,i=i,chosen=k,name=d['name'],size=d['size'],view=d.src,x=d.x,y=d.y,ms=r['ms'],**{a:d[a]for a in ['iou','precision','recall','fp_frame','views']}))
x=pd.DataFrame(rows);assert len(x)==260
m=['iou','precision','recall','fp_frame']
s=x.groupby(['scene','size'])[m].mean().groupby('size').mean()
s.loc['all']=x.groupby('scene')[m].mean().mean()
x.to_csv(T/'supplement/replay.csv',index=False);s.to_csv(T/'supplement/retrospective.csv')
print(s.round(4));print(x[x.name.str.contains('红盖小罐')][['name','chosen','iou']])

