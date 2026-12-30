import sys,csv,statistics
from pathlib import Path
metrics=Path(__file__).resolve().parents[1]/'metrics'
groups='all small large five B B_five garden horse scan24 scan97'.split()
ts=['sam1','sam2','dinov3','radio']
print('tag',' '.join(groups+ts))
for k in sys.argv[1:]:
 p=metrics/f'p11_{k}.csv'
 if not p.exists():continue
 u={(r['teacher'],r['group']):100*float(r['iou']) for r in csv.DictReader(p.open(encoding='utf-8-sig'))}
 print(k,*(f'{statistics.mean(u[t,j]for t in ts):5.2f}'for j in groups),*(f'{u[t,"all"]:5.2f}'for t in ts))
