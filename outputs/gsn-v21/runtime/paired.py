"""Adjacent comparisons on both test sets with every click computed twice."""
from speed import *
import pandas as pd
W=J/'runtime'
def compare(s,t,ix):
    tag=job(s,t);dst=W/f'paired/{tag}.json';dst.parent.mkdir(exist_ok=True)
    if dst.exists():return
    rays=[]
    for root in [J,J/'confirm']:
        for r in read(root/'objects/query21.csv'):
            if r['scene']==s:rays.append(dict(view=int(r['src']),x=int(r['x']),y=int(r['y'])))
    with tempfile.TemporaryDirectory(dir=L/'tmp')as tmp:
        d=Path(tmp);configure(s,t,d,{'U21':meta(J/'metrics/lock')['methods']['U21']})
        rec=meta(d/'meta');rec['prime']=prime(s,t);(d/'meta.json').write_text(json.dumps(rec))
        (d/'paired.json').write_text(json.dumps(dict(rays=rays,swap=ix%2)))
        subprocess.run(['node','--v8-pool-size=1',W/'paired.cjs',d],check=True)
        data=meta(d/'paired-output')
        assert len(data)==len(rays)*2
        dst.write_text(json.dumps(data))
    print(tag,len(rays),flush=True)
def summary():
    out=[]
    for file in sorted((W/'paired').glob('*.json')):
        tag=file.stem;s,t=tag.split('_')
        ids=[]
        for root in [J,J/'confirm']:
            q=[r for r in read(root/'objects/query21.csv')if r['scene']==s]
            proof=meta(root/f'metrics/proof/{tag}_U21')['trace']['rec']
            for row,orig in zip(q,proof,strict=True):
                ids.append((row,orig,'main'if root==J else 'confirm'))
        for item in meta(file):
            row,orig,split=ids[item['idx']]
            for arm in ['native','original']:
                r=item[arm]
                assert (orig['seed'],orig['sha'],orig['N'])==(r['seed'],r['ids_sha'],r['count'])
                assert all(orig[k]==v for k,v in r['events'].items())
                out.append(dict(scene=s,teacher=t,variant=arm,split=split,size=row['size'],q=int(row['q']),target=row['name'],first=arm==item['first'],
                            repeat=item['pass'],**{k:r[k]for k in ['elapsed','ray','instance','pulse','cpu','count','ids_sha']}))
    f=pd.DataFrame(out);assert len(f)==4*(540+192)
    f.to_csv(W/'paired.csv',index=False)
    rows=[]
    for split,g in f.groupby('split'):
        for cycle,h in g.groupby('repeat'):
            for k,b in h.groupby('variant'):
                for size,a in [('all',b),*b.groupby('size')]:
                    rows.append(dict(split=split,repeat=cycle,variant=k,size=size,n=len(a),p50=a.elapsed.median(),p95=a.elapsed.quantile(.95),
                         p99=a.elapsed.quantile(.99),maximum=a.elapsed.max(),over100=int((a.elapsed>100).sum()),cpu95=a.cpu.quantile(.95),
                         ray95=a.ray.quantile(.95),pulse95=a.pulse.quantile(.95)))
    r=pd.DataFrame(rows)
    r.to_csv(W/'paired_summary.csv',index=False)
    print(r.query('size!="small"')[['split','repeat','variant','size','n','p50','p95','maximum','over100']].round(3).to_string(index=False))
if __name__=='__main__':
    validate()
    if '--run'in sys.argv:
        for i,(s,t)in enumerate([(s,t)for s in SCENES for t in FIELDS]):compare(s,t,i)
    summary()
