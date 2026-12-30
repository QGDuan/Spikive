"""Web ablations: retain every pairing and verify seeds and projection cameras."""
import csv,json,statistics
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parents[1];M=D/'metrics'
def rows(key):
    f=(D.parent/'gsn-v11/metrics' if key=='W11release' else M)/f'p11_{key}_views.csv'
    with f.open(encoding='utf-8-sig')as fp:r=list(csv.DictReader(fp))
    assert len(r)==3044
    return r
def write(name,items):
    with (M/name).open('w',encoding='utf-8-sig')as fp:
        out=csv.DictWriter(fp,fieldnames=list(items[0]));out.writeheader();out.writerows(items)
def groups(r):
    yield 'views'
    source=r['source']=='True'
    if source:yield 'clicks'
    if r['size']=='dtu':
        yield r['scene']
    elif r['direction']=='A':
        if source:yield 'five'
        if r['click']=='0':
            if source:
                yield 'main';yield r['size'];yield r['scene']
            else:yield 'B'
tags=['W11release','W12Local','W12Fixed','W12Same','W12Flat','W12Posterior','W12NoSH','W12Near','W12Dense','W12','U12']
ref=rows('W12')
out=[]
for tag in tags:
    actual=rows(tag)
    pool=defaultdict(list)
    for a,b in zip(actual,ref):
        assert all(a[k]==b[k]for k in 'teacher scene direction idx click src view picked x y gt_px'.split())
        for group in groups(a):
            for t in ('mean',a['teacher']):
                pool[t,group].append((a,b))
    assert len(pool['mean','main'])==172 and len(pool['mean','clicks'])==1608
    for (t,g),r in pool.items():
        x=lambda k:statistics.mean(float(a[k])for a,b in r)*100
        delta=[(float(a['iou'])-float(b['iou']))*100 for a,b in r]
        out.append(dict(method=tag,teacher=t,group=g,n=len(r),iou=x('iou'),precision=x('precision'),recall=x('recall'),
            delta_vs_web_pp=statistics.mean(delta),larger=sum(v>0 for v in delta),equal=sum(v==0 for v in delta),
            smaller=sum(v<0 for v in delta),same_order=sum(a['sha256']==b['sha256']for a,b in r)))
        if tag=='W12Dense':assert out[-1]['same_order']==len(r)
    print(tag,*[round(next(a['iou']for a in out if a['method']==tag and a['teacher']=='mean'and a['group']==g),2)for g in ('main','small','large','B','scan24','scan97','clicks','views')])
write('ablation12.csv',out)
