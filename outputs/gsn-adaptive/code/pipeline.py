"""Pipelined work queue. No original checkpoints or results are overwritten."""
import os,time,json,subprocess,sys
from pathlib import Path
from stage import source,workdir,W,ROOT,STEPS,OUT
jobs=[(arm,sc) for sc in ['lounge','room','scan97','truck','horse','bonsai','garden','scan24'] for arm in ['guided','control']]
def ready(task,arm,sc):
    p=source(sc,arm)
    return dict(train=(workdir(sc,arm)/'success.json').exists() or (p/'DONE').exists(),
                contacts=(p/'DONE').exists(),graph=(p/'net/ready').exists(),
                time=(OUT/'models'/f'{sc}_{arm}_temporal.bin').exists(),
                eval=(OUT/'metrics'/f'results_{arm}_{sc}.csv').exists())[task]
def queue(task):
    prior=dict(contacts='train',graph='contacts',time='graph',eval='time')[task]
    errors=set()
    while True:
        todo=[(a,s) for a,s in jobs if (a,s) not in errors and not ready(task,a,s)]
        if not todo:break
        candidates=[(a,s) for a,s in todo if ready(prior,a,s)]
        if not candidates:
            time.sleep(3);continue
        arm,sc=candidates[0]
        print('begin',task,arm,sc,flush=True)
        t=time.time()
        log=W/f'logs/{task}-{arm}-{sc}.log'
        with log.open('w') as f:
            x=subprocess.run([sys.executable,'-u',str(ROOT/'stage.py'),task,arm,sc],stdout=f,stderr=subprocess.STDOUT)
        if x.returncode or not ready(task,arm,sc):
            errors.add((arm,sc));print('failed',task,arm,sc,flush=True)
        else:print('ok',task,arm,sc,time.time()-t,flush=True)
    if errors:raise RuntimeError(errors)
if __name__=='__main__':queue(sys.argv[1])
