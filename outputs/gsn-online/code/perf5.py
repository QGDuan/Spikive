"""Interleaved warm Python -> native CPU timing, one core, no picking or painting.
Each query previously used in scoring is replayed. Enforce FNV and count parity.
"""
import csv, gc, time, sys, os, random, json
from pathlib import Path
import numpy as np
from stage5 import OUT,net,post,path_for,ready,SCENES
from temporal import Temporal
from pulse5 import Pulse5
from scale_relative import ScaleRelative

M=OUT/'metrics'
OLD=OUT.parent/'gsn-adaptive'
def source(p):
    with p.open(encoding='utf-8-sig') as f:return [r for r in csv.DictReader(f) if r['source']=='True']
def save(p,records):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,list(records[0]));wr.writeheader();wr.writerows(records)
    tmp.replace(p)
def key(r):return tuple(r[k] for k in ('idx','direction','click','src'))
def measure(arm,sc,reps=11):
    assert arm=='v5'
    from eval5 import near_model,fnv
    d=Temporal(sc,net(arm,sc),post(arm,sc))
    p=Pulse5(arm,sc,d)
    path=path_for(arm,sc)
    a=Pulse5(arm,sc,d)
    a.model[:]=np.fromfile(OUT/f'models/aligned_{sc}.bin',dtype=np.uint8).reshape(3,-1)
    relative=ScaleRelative(sc,d,path,policy=p.model)
    align=ScaleRelative(sc,d,path,policy=a.model)
    knn=near_model(path)
    old=OUT.parents[1]/'work/interactive/adaptive/guided'/sc/'samples'
    v4=Temporal(sc,next(old.iterdir())/'net',OLD/f'models/{sc}_guided_temporal.bin')
    arms={'v4':lambda s:v4.click(s,'guarded')[0], 'near':lambda s:knn.click(s)[0],
          'guarded':lambda s:d.click(s,'guarded')[0], 'joint':lambda s:p.click(s)[0],
          'aligned':lambda s:a.click(s)[0],
          'relative':lambda s:relative.click(s,base=p.click(s)[0],direct=False)['relative'],
          'aligned_scale':lambda s:align.click(s,base=a.click(s)[0],direct=False)['relative']}
    data=source(M/f'eval_{arm}_{sc}.csv')+source(M/f'relative_{arm}_{sc}.csv')+source(M/f'aligned_{sc}.csv')
    indices={(r['method'],key(r)):r for r in data if r['method'] in arms}
    oldrows=source(OLD/f'metrics/results_guided_{sc}.csv')
    indices.update({('v4',key(r)):r for r in oldrows if r['method']=='guarded'})
    queries=[key(r) for r in data if r['method']=='joint']
    pairs=[(k,q) for q in queries for k in arms if int(indices[k,q]['seed'])>=0]
    assert len(indices)==len(queries)*len(arms)
    watch={z:[] for z in pairs}
    for method,q in pairs:
        r=indices[method,q]
        ids=arms[method](int(r['seed']))
        assert (len(ids),fnv(ids))==(int(r['n']),int(r['hash'])),(sc,method,q)
    rng=random.Random(7563)
    gc.disable()
    try:
        for rep in range(reps):
            order=queries.copy();rng.shuffle(order)
            for q in order:
                methods=list(arms);rng.shuffle(methods)
                for k in methods:
                    s=int(indices[k,q]['seed'])
                    if s<0:continue
                    run=arms[k]
                    t=time.perf_counter_ns();c=time.thread_time_ns()
                    x=run(s)
                    c=time.thread_time_ns()-c;t=time.perf_counter_ns()-t
                    watch[k,q].append((t*1.e-6,c*1.e-6))
                    del x
    finally:gc.enable()
    rows=[]
    for (k,q),values in watch.items():
        r=indices[k,q]
        x,y=np.array(values).T
        rec={f:r[f] for f in ('scene','idx','direction','click','src','seed','name','size','n','hash')}
        rec.update(method=k,ms=float(np.median(x)),cpu_ms=float(np.median(y)),reps=reps,
            sum_wall_ms=x.sum(),sum_cpu_ms=y.sum(),cpu_pct=100*y.sum()/x.sum())
        rows.append(rec)
    save(M/f'perf_{arm}_{sc}.csv',rows)
    print('checks',sc,len(pairs),flush=True)

def queue():
    if hasattr(os,'sched_setaffinity'):
        cpu=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpu[min(7,len(cpu)-1)]})
    for sc in SCENES:
        if ready('perf','v5',sc):continue
        while not all((M/f'{tag}_{sc}.csv').exists() for tag in ('aligned','relative_v5')):time.sleep(5)
        measure('v5',sc)
if __name__=='__main__':queue()
