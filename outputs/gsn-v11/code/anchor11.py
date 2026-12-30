"""Measure all streams against one common reference, previous public SAM1. Never invoked by training."""
from pathlib import Path
import csv,statistics
from collections import defaultdict
root=Path(__file__).resolve().parents[1]
m=root/'metrics'
teachers=('sam1','sam2','dinov3','radio')
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (m/name).open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def key(r):return tuple(r[k]for k in ('scene','direction','idx','click','src','x','y','view','name','gt_px','size'))
old={key(r):r for r in read(root.parent/'gsn-v10/metrics/g10_WZ_views.csv') if r['teacher']=='sam1'}
assert len(old)==761
results=[];cases=[]
for method in ['U0release','W11release','U0repeat']:
    table=read(m/f'p11_{method}_views.csv')
    z=defaultdict(list)
    for teacher in teachers:
        rr=[r for r in table if r['teacher']==teacher]
        assert len(rr)==761 and set(key(r) for r in rr)==old.keys()
        for row in rr:
            a=old[key(row)]
            if row['view']!=row['src']:continue
            main=row['direction']=='A' and row['click']=='0'
            sel=['click402']
            if main:
                sel+=['total60','dtu17' if row['size']=='dtu' else 'main43',row['size']]
            x,y=100*float(a['iou']),100*float(row['iou'])
            for group in sel:
                for t in (teacher,'all'):z[t,group].append((x,y,a['picked']==row['picked']))
            if main:
                cases.append(dict(method=method,teacher=teacher,**{k:row[k] for k in ('scene','idx','name','size','src','x','y','picked')},old_picked=a['picked'],sam1_wz=x,current=y,delta_pp=y-x))
    for (t,group),v in z.items():
        if group=='dtu':continue
        n=len(v);a,b,same=zip(*v)
        d=[y-x for x,y,_ in v]
        results.append(dict(method=method,teacher=t,group=group,n=n,old_sam1=statistics.mean(a),new=statistics.mean(b),delta_pp=statistics.mean(d),median_delta=statistics.median(d),same_pick=sum(same),no_drop=sum(x>=0 for x in d),within_3_or_better=sum(x>=-3 for x in d),within_5_or_better=sum(x>=-5 for x in d),drop_over_10=sum(x< -10 for x in d)))
save('sam1_anchor11.csv',results);save('sam1_anchor11_cases.csv',cases)
