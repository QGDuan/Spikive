"""Corrected short replicas paired with long runs, including earlier checkpoints on identical rays."""
from analysis_extended import *
O=ROOT.parent/'gsn-rbf-pulse/metrics'
def short(sc):
    if sc in ('room','scan97','truck'):
        v='repeat'if sc=='truck'else 'fixed'
        path=O/f'long_{v}_{sc}_1500.csv'
        with path.open(encoding='utf-8-sig')as f:
            return [{**r,'direction':'A','n_gs':r['neurons']} for r in csv.DictReader(f)if r['method']=='relay']
    return [r for r in read(f'results_short_{sc}.csv') if r['direction']=='A' and r['method']=='same']
def run(partial=False):
    rows=[];sums=[];gallery={}
    for sc in SCENES:
        if partial and not (M/f'bench_guided_{sc}.csv').exists():continue
        def get(arm):
            if arm=='fresh':return short(sc)
            return [r for r in read(f'results_{arm}_{sc}.csv')if r['method']=='same' and r['direction']=='A']
        def key(r):return tuple(r[k]for k in ('idx','click','x','y','view','source'))
        choices=['old','fresh','control','guided']
        dd={a:{key(r):r for r in get(a if a!='fresh' or sc!='scan24' else 'old')}for a in choices}
        assert all(set(dd[a])==set(dd['old'])for a in choices)
        for q,z in dd['old'].items():
            d={k:z[k]for k in ('scene','name','idx','size','click','src','x','y','view','source')}
            for a in choices:
                r=dd[a][q]
                for k in ('iou','psnr','n_gs','seed','step'):
                    d[a+'_'+k]=float(r[k])if k in ['iou','psnr'] else int(r[k])
            rows.append(d)
    if not partial:assert len(rows)==421
    write('iteration_pairs',rows)
    for g in ['all','five','B','B_five','small','large',*SCENES]:
        def keep(r):
            if r['size']=='dtu':return r['scene']==g
            if r['click']!='0'and g not in ['five','B_five']:return False
            if r['source']=='False':return g in ['B','B_five']
            return g in ['all','five',r['size'],r['scene']]
        pp=[r for r in rows if keep(r)]
        if not pp:continue
        u=dict(group=g,n=len(pp))
        for a in choices:
            u[a]=mean(r[a+'_iou']for r in pp)
            ps={(r['scene'],r['view']):r[a+'_psnr']for r in pp}
            u[a+'_psnr']=mean(ps.values())
        u['repair_shift']=u['fresh']-u['old'] if g!='scan24' else ''
        u['long_delta']=u['control']-u['fresh'] if g!='scan24' else ''
        u['density_delta']=u['guided']-u['control']
        u['combined']=u['guided']-u['old']
        sums.append(u);gallery[g]=u
        print(g,len(pp),*[f'{u[x]:.5f}' for x in choices])
    write('iteration_summary',sums)
    speed={}
    if (M/'matched_timing.csv').exists():
        for z in read('matched_timing.csv'):speed[z['group']+'.'+z['method']]={k:float(v)for k,v in z.items()if k not in ['group','method']}
    p=ROOT/'iterations.js'
    p.write_text('window.STEPS='+json.dumps(gallery)+';window.SPEED='+json.dumps(speed)+';\n')
if __name__=='__main__':run('--partial'in sys.argv)
