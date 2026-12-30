#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/u11.sh"
export V11_RGB="$P11_TMP/direct"
"$py" -Bu code/validate11.py U0release W11release
"$py" -B - <<'PY'
from pathlib import Path
import csv,os,json
rows=[]
for k in ('U0release','W11release'):
 t='p11_'+k+'_views.csv'
 sel=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
 before=sel(Path('metrics')/t);after=sel(Path(os.environ['V11_RGB'])/t)
 assert len(before)==len(after)==3044
 v=[]
 for a,b in zip(before,after):
    assert all(a[t]==b[t]for t in ('teacher','scene','seed','idx','view','sha256','gt_px'))
    if a['iou']!=b['iou']:v.append(dict(teacher=b['teacher'],sc=b['scene'],name=b['name'],id=b['idx'],click=b['click'],view=b['view'],a=float(a['iou']),b=float(b['iou'])))
 rows.append(dict(set=k,n=len(before),mismatch=len(v),items=v))
 print(k,len(v))
Path('metrics/rgb11.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
PY
