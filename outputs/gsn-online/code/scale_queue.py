"""Run the additional scale intervention once upstream alpha evaluation is ready.
No CUDA context while waiting for training; scene-specific workers are isolated.
"""
from pathlib import Path
import csv,sys,subprocess,time
from stage5 import OUT,TMP,SCENES,ready

JOBS=[(a,s) for s in SCENES for a in ['v5','paired','key','input']
      if a in ('v5','paired') or s in ('horse','garden')]
assert len(JOBS)==len(set(JOBS))==20

def done(arm,scene):
    pred=OUT/f'metrics/relative_{arm}_{scene}.csv'
    dest=TMP/'relative_masks'/arm
    if not pred.is_file() or not dest.is_dir():return False
    with pred.open(encoding='utf-8-sig') as f:
        masks=[dest/f"{scene}_{z['idx']}_{z['view']}.npz"
               for z in csv.DictReader(f) if z['direction']=='A' and z['click']=='0']
    return bool(masks) and all(p.is_file() and p.stat().st_size>0 for p in masks)

def queue():
    errors=[]
    todo=[job for job in JOBS if not done(*job)]
    print('pending',len(todo),flush=True)
    while todo:
        free=[(a,s) for a,s in todo if ready('eval',a,s)]
        if not free:
            time.sleep(3);continue
        arm,sc=free[0]
        t=time.perf_counter()
        print('begin',arm,sc,flush=True)
        with (OUT/f'logs/relative-{arm}-{sc}.log').open('w') as log:
            child=subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('scale_replay.py')),f'{arm}/{sc}'],
                                 stdout=log,stderr=subprocess.STDOUT)
        todo.remove((arm,sc))
        if child.returncode or not done(arm,sc):
            errors.append((arm,sc));print('FAILED',arm,sc,flush=True)
        else:print('ok',arm,sc,round(time.perf_counter()-t,2),'pending',len(todo),flush=True)
    if errors:raise RuntimeError(errors)
    print('completed',len(JOBS),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--status']:
        for a,s in JOBS:print(a,s,'done' if done(a,s) else 'ready' if ready('eval',a,s) else 'waiting')
    elif not sys.argv[1:]:queue()
    else:raise ValueError('usage: scale_queue.py [--status]')
