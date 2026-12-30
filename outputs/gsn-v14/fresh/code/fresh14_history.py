"""Collect only historically requested photo pixels for exclusion, never predicted regions."""
from pathlib import Path
import csv, hashlib, json
from fresh14_sample import STORE, HIST, SCENES, OUT, sha, table, lock
sources=[]
all_pixels=set()
def add(path,rows,reason):
    points=set()
    for row in rows:
        # Ignore prior projects with other geometry and named scenes.
        scene=row.get('scene','')
        if not scene:
            if 'scan24' in str(path):scene='scan24'
            if 'truck' in str(path):scene='truck'
        if scene not in SCENES:continue
        try:
            x,y=map(int,[row['x'],row['y']])
        except ValueError:continue
        # Unknown camera means exclude this integer (x,y) at every view in that scene.
        view=int(row.get('src')or row.get('camera')or row.get('view')or -1)
        points.add((scene,view,x,y))
    if not points:return
    sources.append(dict(path=str(path.relative_to(STORE)),mode=reason,sha256=sha(path.read_bytes()),n=len(points)))
    all_pixels.update(points)
for project in sorted(STORE.iterdir()):
    if not project.is_dir() or project.name in ('gsn-v14',) or not project.name.startswith(('gsn-','scan24')):continue
    for path in sorted(project.rglob('*.csv')):
        with path.open(encoding='utf-8-sig',newline='')as f:
            rows=csv.reader(f)
            h=next(rows,[])
            if not {'x','y'}<=set(h):continue
            keep=[(col,h.index(col))for col in ['scene','src','camera','view','x','y'] if col in h]
            add(path,({col:a[idx] for col,idx in keep if idx<len(a)}for a in rows if a),'csv')
for f in sorted(STORE.glob('gsn-*/ray/examples6.json')):
    if 'v14'in str(f):continue
    add(f,(dict(row,scene=sc)for sc,items in json.loads(f.read_bytes()).items()for row in items),'example')
for f in sorted(STORE.glob('gsn-*/metrics/qa*_web.json')):
    if 'gsn-v14' in str(f):continue
    rows=json.loads(f.read_bytes()).get('records',[])
    add(f,({**r,'x':round(float(r['x'])),'y':round(float(r['y']))}for r in rows if r.get('idx')=='free' and r.get('x')!=None and r.get('y')!=None),'free_unknown_view')
lock(OUT/'history_pixels.csv',table([dict(scene=sc,view=v,x=x,y=y) for sc,v,x,y in sorted(all_pixels)]))
lock(OUT/'history_sources.csv',table(sources))
print(len(sources),'files',len(all_pixels),'unique historical positions',sum(v<0 for _,v,x,y in all_pixels),'with unknown view')
