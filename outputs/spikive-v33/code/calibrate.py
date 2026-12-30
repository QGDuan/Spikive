"""Historical V31 development clicks only. Offline, does not fit anything."""
from readout import *
import json,glob,pandas as pd
x=[i for f in sorted(glob.glob("triple/old/*.json")) for i in json.load(open(f)) if i['mode']=='Nested']
d=pd.read_csv('triple/points.csv')
r=Readout(json.load(open('learn/readout.json')))
for method in ['if','mlp','mean']:
    rows=[]
    for z in x:
        layer,e=r.decision(z,method)
        if z['scene']=='d_kitchen' and z['i']>=6:print(method,z['i'],layer,np.round(list(e.values()),3))
        rows.append(dict(scene=z['scene'],i=z['i'],arm='Nested_'+['part','middle','whole'][layer],**e))
    p=d.merge(pd.DataFrame(rows))
    p.to_csv('triple/dev-'+method+'.csv',index=False)
    print(pd.crosstab(p['size'],p['arm']))
    print(p.groupby(['size','scene'])[['iou','precision','recall','fp_frame']].mean().groupby('size').mean().round(3))
    print(p.groupby('scene')[['iou','precision','recall','fp_frame']].mean().mean().round(3).values)

