"""Export only aggregate, paired evaluation results. No seeds, photographs or teacher masks."""
from pathlib import Path
import csv, json, sys
from collections import defaultdict
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
C=Path(sys.argv[1]).resolve()
DEST=ROOT/'docs/results'
DEST.mkdir(exist_ok=True,parents=True)
names=[row['name'] for row in json.loads((ROOT/'versions/models.json').read_text())['versions']]
def rows(src):
    with (C/src).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def export(dest,data):
    with (DEST/dest).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        for row in data:
            assert set(row)==set(data[0])
            w.writerow(row)
def clean(row):
    return {k.replace('V0.1-M','V0.1M'):v.replace('V0.1-M','V0.1M') for k,v in row.items()}
def table(src,dst,**attrs):
    data=[clean(x) for x in rows(src) if all(x[k]==v for k,v in attrs.items())]
    export(dst,data)
    return data

table('judge/scores_pct.csv','scores_pct.csv')
table('judge/effects.csv','paired_pp.csv',mode='cross',batch='pooled')
table('judge/sensitivity.csv','disjoint_fraction.csv',mode='cross',branch='disjoint')
table('judge/sensitivity_effects.csv','disjoint_pp.csv',mode='cross')
table('diagnostic/summary.csv','intervention_fraction.csv')
table('diagnostic/effects.csv','intervention_pp.csv')
table('results/latency.csv','latency_ms.csv')
by=defaultdict(dict)
for r in rows('judge/scene.csv'):
    if (r['batch'],r['mode'],r['subset'])!=('pooled','cross','all'):continue
    name=clean(r)['arm']
    assert name in names and name not in by[r['scene']]
    by[r['scene']][name]=r
assert len(by)==28
summary=[]
for s,g in sorted(by.items()):
    assert set(names)==set(g)
    assert len({(x['physical'],x['clicks'],x['views']) for x in g.values()})==1
    p=g[names[0]]
    summary.append(dict(scene=s,physical=p['physical'],clicks=p['clicks'],views=p['views'],
                        **{k:f"{100*float(g[k]['iou']):.8f}" for k in names}))
assert len({p['physical'] for p in summary})==19
assert sum(int(x['clicks']) for x in summary)==465 and sum(int(x['views']) for x in summary)==781
export('scenes_pct.csv',summary)
print('28-scene mIoU', {k:round(mean(float(r[k]) for r in summary),4) for k in names})
# In the earlier experiment "Direct" meant the C control with feature-derived
# addresses. Never alias it to today's direct model.
legacy={'Init':'U_init_only','Direct':'U_with_mask_loss','V0.1-M':'V0.0-WB'}
ctrl=[]
for r in rows('../spikive-0/judge/effects.csv'):
    if (r['batch'],r['mode'],r['subset'],r['metric'])==('pooled','cross','all','iou'):
        for k in ('arm','baseline'): r[k]=legacy.get(r[k],r[k])
        ctrl.append(r)
export('legacy_controls_pp.csv',ctrl)
export('wb_restore_fraction.csv',[dict(r,branch='V0.0-WB') for r in rows('../spikive-0/results/part.csv') if r['branch']=='M'])
events=[r for r in rows('judge/events.csv') if r['arm']=='V0.1-M']
assert len(events)==465
first=sum(int(float(r['first'])) for r in events)
total=sum(int(r['selected'])-1 for r in events)
cross=sum(int(r['cross']) for r in events)
assert sum(int(r['same']) for r in events)+cross==total
stats=json.loads((C/'ui/sh.json').read_text())['totals']
proof=json.loads((C/'ui/live/confirmed.json').read_text())
assert proof['pass'] and proof['versions']==names
out={'non_seed':total,'first':first,'local_same':total-first-cross,'local_cross':cross,
     'edges':stats,'http':json.loads((C/'qa/http-8793.json').read_text()),
     'browser':{k:proof[k] for k in ('scenes','inputs','versions','orderedIDs','membership','sameAsPreview','pass')}}
(DEST/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
