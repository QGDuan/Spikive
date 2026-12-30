"""Verify the independently re-picked live-ray run against ordered single-click evidence."""
from pathlib import Path
import pandas as pd,numpy as np,json
D=Path(__file__).parent;J=D.parent
def summarize():
    results=[];slots=[]
    q=pd.read_csv(J/'objects/query21.csv')
    for p in sorted((D/'traces').glob('*.json')):
        x=json.loads(p.read_bytes())
        spec=json.loads((J/f'metrics/proof/{p.name}').read_bytes())
        scene=x['scene'];t=x['teacher'];arm=x['method']
        assert spec['model']['feature']==x['feature'] and spec['model']['ply']==x['ply']
        assert spec['model']['model21']==x['model']
        assert p.stem==f'{scene}_{t}_{arm}'
        slots.append(dict(scene=scene,teacher=t,method=arm,load=x['load'],queries=len(x['rows'])))
        for r,row,s in zip(x['rows'],q[q.scene==scene].sort_values('q').itertuples(),spec['trace']['rec'],strict=True):
            assert (r['view'],r['x'],r['y'])==(row.src,row.x,row.y)
            assert (r['seed'],r['count'],r['ids_sha'])==(s['seed'],s['N'],s['sha'])
            a={k:v for k,v in r.items()if k not in ['waves','events']}
            assert abs(r['elapsed']-r['ray']-r['instance'])<1e-5
            results.append(dict(scene=scene,teacher=t,method=arm,q=row.q,idx=row.idx,name=row.name,size=row.size,**a))
    df=pd.DataFrame(results)
    assert len(df)==1620 and len(slots)==96
    df.to_csv(D/'queries.csv',index=False)
    pd.DataFrame(slots).to_csv(D/'models.csv',index=False)
    rows=[]
    for size,a in [('all',df),*df.groupby('size')]:
        for k,b in a.groupby('method'):
            o=dict(size=size,method=k,queries=len(b),over100=int((b.elapsed>100).sum()))
            for term in ['elapsed','ray','instance','anchor','pulse','cpu']:
                for p in [.5,.95,.99]:
                    o[term+str(int(100*p))]=b[term].quantile(p)
            o['worst']=b.elapsed.max()
            rows.append(o)
    table=pd.DataFrame(rows)
    table.to_csv(D/'summary.csv',index=False)
    print(table[['size','method','queries','elapsed50','elapsed95','cpu95','worst','over100']].round(3).to_string(index=False))
    print('Startup ms',pd.DataFrame(slots).groupby('method').load.median())
if __name__=='__main__':summarize()
