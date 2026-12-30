"""Do not pool benchmark conditions, classification is outside both paths."""
from pathlib import Path
import json,pandas as pd,numpy as np
D=Path(__file__).resolve().parent;J=D.parent
def matches():
    fields=sorted((D/'binding').glob('*.json'))
    assert len(fields)==32
    a=pd.DataFrame([r for p in fields for r in json.loads(p.read_bytes())])
    a.to_csv(D/'binding.csv',index=False)
    assert len(a)==540*3+12*3
    b=a.groupby('arm').agg(samples=('n','size'),same_uid=('same_seed','sum'),same_root=('same_mother','sum'),
        avg_selected=('n','mean'),expand95=('expand',lambda x:x.quantile(.95)),total95=('ms',lambda x:x.quantile(.95)))
    b.to_csv(D/'binding_summary.csv')
    print(b.round(3).to_string())
def speed(labels,kernel="speed"):
    q=pd.read_csv(J/'objects/query21.csv')
    old=pd.read_csv(D/'queries.csv')
    slow=old[old.method=='U21']
    df=[]
    for label in labels:
        paths=sorted((D/kernel).glob('*_'+label+'.json'));assert len(paths)==32
        for p in paths:
            k=json.loads(p.read_bytes());s=k['scene'];t=k['teacher']
            check=json.loads((J/'metrics/proof'/p.name).read_bytes())['trace']['rec']
            for r,row,proof in zip(k['rows'],q[q.scene==s].sort_values('q').itertuples(),check,strict=True):
                assert (r['view'],r['x'],r['y'])==(row.src,row.x,row.y)
                assert (r['seed'],r['count'],r['ids_sha'])==(proof['seed'],proof['N'],proof['sha'])
                assert all(proof[kk]==v for kk,v in r['events'].items())
                df.append(dict(scene=s,teacher=t,method=label,q=row.q,size=row.size,prime=k['primeMs'],load=k['load'],
                    **{kk:v for kk,v in r.items() if kk not in ['events','waves']}))
    d=pd.DataFrame(df);d.to_csv(D/(kernel+'.csv'),index=False)
    agg=[]
    for variant,a in [('original',slow),*d.groupby('method')]:
        for size,g in [('all',a),*a.groupby('size')]:
            row=dict(variant=variant,size=size,samples=len(g),over100=int((g.elapsed>100).sum()),max=g.elapsed.max())
            for k in ['elapsed','instance','pulse','cpu','ray']:
                for b in [50,95,99]:row[k+str(b)]=g[k].quantile(b/100)
            agg.append(row)
    table=pd.DataFrame(agg)
    table.to_csv(D/('accelerated.csv' if kernel=='speed' else 'native_summary.csv'),index=False)
    print(table[['variant','size','samples','elapsed50','elapsed95','cpu95','max','over100']].round(3).to_string(index=False))
    print(d.drop_duplicates(['scene','teacher','method']).groupby('method')[['load','prime']].median().round(2))
if __name__=='__main__':
    import sys
    matches()
    speed(['U21','NoMoment21']if '--both'in sys.argv else ['U21'],'vector'if '--native'in sys.argv else 'speed')
