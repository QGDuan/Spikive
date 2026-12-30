import sys,csv,statistics,collections
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'metrics'
def index(tag):
 a=collections.defaultdict(list)
 for r in csv.DictReader((root/f'p11_{tag}_views.csv').open(encoding='utf-8-sig')):
    if r['direction']=='A'and r['source']=='True' and r['click']=='0':
      a[r['scene'],r['size'],r['name']].append([100*float(r[x])for x in ['iou','precision','recall']])
 return a
tags=sys.argv[1:];d=[index(tag)for tag in tags];print(tags)
for k,x in d[0].items():
 z=[statistics.mean(q[0]for q in v[k]) for v in d]
 if max(z)-min(z)>1.5:print(*k,*(round(y,1)for y in z))
