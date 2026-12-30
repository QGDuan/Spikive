"""Check paired final ledgers before republishing the offline timing lab.

Writes metrics/temporal_validation.json and temporal_scale_local_proxy.csv.
No renderer or GPU is used. Supports --watch while the parent runs new arms.
"""
from __future__ import annotations
import argparse
import json
import time
from collections import defaultdict
from temporal import ROOT,SCENES
from temporal_benchmark import read,write

M=ROOT/'metrics'
ARMS=('old','control','guided')

def ready():
    if not all((M/f'bench_{a}_{s}.csv').is_file() for a in ARMS for s in SCENES):return False
    q=M/'temporal_overlap_projection.csv'
    if not q.is_file():return False
    dense={r['arm']:int(r['scenes']) for r in read(q) if r['scene']=='all' and r['scope']=='all'}
    if any(dense.get(a)!=8 for a in ARMS):return False
    q=M/'budget_guided_summary.csv'
    if not q.is_file():return False
    entries=[r for r in read(q) if r['route']=='both' and r['mode']=='adaptive' and r['training']=='4096']
    return {r['scene'] for r in entries}==set(SCENES)|{'all'}

def key(r):
    return tuple(r[k] for k in ('arm','scene','idx','direction','click','src','view'))

def validate():
    outcomes={key(r):r for r in read(M/'temporal_overlap_view.csv')}
    reserved={(r['arm'],r['scene'],r['seed']):r for r in read(M/'temporal_overlap_probe.csv')}
    parsed=defaultdict(dict)
    for arm in ARMS:
        checks=queries=0
        for scene in SCENES:
            scores=read(M/f'results_{arm}_{scene}.csv')
            decisions=read(M/f'decisions_{arm}_{scene}.csv')
            flags={(r['direction'],r['idx'],r['click'],r['src']):r for r in decisions}
            for rec in scores:
                if rec['method']!='scale':continue
                decision=flags[rec['direction'],rec['idx'],rec['click'],rec['src']]
                row=outcomes[key(rec)]
                if row['route']!='miss':
                    assert row['selected']==decision['selected']
                assert abs(float(rec['iou'])-float(row['conditional']))<1.e-12
                checks+=1
                queries+=rec['source']=='True'
            timing=read(M/f'bench_{arm}_{scene}.csv')
            actual=read(M/f'cpu_{arm}_{scene}.csv')
            obs={(r['direction'],r['idx'],r['click'],r['src'],r['method']):r for r in timing}
            for r in actual:
                record=obs[r['direction'],r['idx'],r['click'],r['src'],r['method']]
                assert all(r[k]==record[k] for k in ['seed','n','reads','waves','cpu_ms','ms'])
        assert checks==761 and queries==402
        parsed[arm].update(paired_clicks=queries,projected_masks=checks)
    for arm,file in [('old','temporal_budget'),('guided','budget_guided')]:
        training=read(M/f'{file}.csv')
        assert len(training)==24
        for r in training:
            sc=r['scene']
            model_name=sc if arm=='old' else f'{sc}_{arm}'
            config=json.loads((ROOT/f'models/{model_name}_temporal.json').read_text())
            if r['training']=='1024':
                assert r['model_sha256']==config['model_sha256']
                assert r['probe_sha256']==config['fit_probes_sha256']
        proxy=read(M/f'{file}_probe.csv')
        n=0
        for r in proxy:
            if r['training']!='1024' or r['mode']!='adaptive' or r['route']!='local':continue
            z=reserved[arm,r['scene'],r['seed']]
            assert abs(float(r['iou'])-float(z['teacher_adaptive']))<1.e-12
            assert r['predicted']==z['adaptive_n'] and r['base']==z['base']
            n+=1
        assert n==sum(k[0]==arm for k in reserved)
        parsed[arm].update(verified_probe_sets=n,recreated_models=8)
    proxy_report=[]
    for arm in ARMS:
        for scene in ('all',*SCENES):
            points=[row for key,row in reserved.items() if key[0]==arm and (scene=='all' or key[1]==scene)]
            if not points:continue
            pairs=[(float(r['exact_j']),float(r['teacher_adaptive']),int(r['use_adaptive'])) for r in points]
            n=len(pairs)
            proxy_report.append(dict(arm=arm,scene=scene,n=n,
                same=sum(x for x,y,ok in pairs)/n,adaptive=sum(y for x,y,ok in pairs)/n,
                scale=sum(y if ok else x for x,y,ok in pairs)/n,
                fallback=sum(not ok for x,y,ok in pairs),
                improved=sum(not ok and x>y+1e-12 for x,y,ok in pairs),
                worsened=sum(not ok and x<y-1e-12 for x,y,ok in pairs)))
    write('temporal_scale_local_proxy.csv',proxy_report)
    print(dict(parsed),flush=True)
    (M/'temporal_validation.json').write_text(json.dumps(parsed,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--watch',action='store_true')
    ap.add_argument('--timeout',type=int,default=10800)
    args=ap.parse_args()
    t=time.monotonic()
    while not ready():
        if not args.watch:raise SystemExit('Incomplete ledgers. Use --watch to wait.')
        if time.monotonic()-t>args.timeout:raise TimeoutError('Incomplete ledgers.')
        time.sleep(5)
    validate()
