"""Matched graph and CPU controls. Single thread including return of IDs, randomized trials."""
import gc,os,sys,json,time,random
from collections import defaultdict
import numpy as np
from temporal_benchmark import fnv,read,write
from temporal import ROOT,SCENES
from eval_extended import networks
M=ROOT/'metrics'
def measure(s):
    a='guided'
    rows=read(M/f'results_{a}_{s}.csv')
    dt,refs=networks(s,a,True)
    fns={k:v.click for k,v in refs.items()}
    for k in ['same','adaptive','guarded','stop','window','carry','short','three','consensus']:
        fns[k]=lambda seed,k=k:dt.click(seed,k)
    def key(z):return (z['idx'],z['click'],z['src'],z['direction'])
    valid={(key(z),z['method']):z for z in rows if z['source']=='True' and int(z['seed'])>=0}
    queries=[q for (q,k)in valid if k=='same']
    rng=random.Random(15)
    trials=defaultdict(list);methods=list(fns)
    for rep in range(-1,13):
        rng.shuffle(queries)
        for q in queries:
            seed=int(valid[q,'same']['seed']);rng.shuffle(methods)
            for k in methods:
                fn=fns[k]
                start=time.perf_counter_ns();cpu=time.thread_time_ns()
                ids,ends,e=fn(seed)
                use=time.thread_time_ns()-cpu;t=time.perf_counter_ns()-start
                base=valid[q,k if k!='relay'else 'same']
                if rep<0:
                    assert fnv(ids)==int(base['hash']) and len(ids)==int(base['n']) and len(ends)==int(base['waves'])
                else:trials[q,k].append((use/1.e6,t/1.e6))
    out=[]
    for (q,k),times in sorted(trials.items()):
        x=valid[q,k if k!='relay'else 'same']
        cpu,wall=np.median(times,axis=0)
        out.append(dict(**{f:x[f]for f in ['scene','idx','name','direction','src','click','seed','n','reads','waves']},method=k,cpu_ms=cpu,ms=wall,cpu_pct=100*cpu/wall))
    write('matched_'+s+'.csv',out)
    print(s,len(queries),'OK',flush=True)
if __name__=='__main__':
    core=11 if 11 in os.sched_getaffinity(0)else min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    todo=list(SCENES)
    while todo:
        for s in list(todo):
            if not (M/f'cpu_guided_{s}.csv').exists():continue
            if not any(r['method']=='consensus' for r in read(M/f'cpu_guided_{s}.csv')):continue
            if not (M/f'matched_{s}.csv').exists() or not any(r['method']=='consensus'for r in read(M/f'matched_{s}.csv')):measure(s);gc.collect()
            todo.remove(s)
        if todo:time.sleep(4)
    table=[z for s in SCENES for z in read(M/f'matched_{s}.csv')]
    totals=[]
    for g in ['all',*SCENES]:
        for m in sorted({z['method']for z in table}):
            rows=[z for z in table if z['method']==m and (g=='all'or z['scene']==g)]
            v,cpu=[np.array([float(z[k])for z in rows])for k in ['ms','cpu_ms']]
            totals.append(dict(group=g,method=m,n=len(v),ms=np.median(v),p95=np.percentile(v,95),avg_ms=v.mean(),cpu_ms=np.median(cpu),cpu_pct=100*cpu.sum()/v.sum(),reps=13,core=core))
    write('matched_timing.csv',totals)
