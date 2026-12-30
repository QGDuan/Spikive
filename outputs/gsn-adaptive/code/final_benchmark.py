"""Validate the scale guard against exact existing neural outcomes and time every mode together."""
from pathlib import Path
from collections import defaultdict
import csv,os,sys,time,random,json,gc
import numpy as np
from temporal import ROOT,SCENES,MODES
from temporal_benchmark import read,write,fnv
from eval_extended import networks,W
M=ROOT/'metrics'
def key(z):return tuple(z[f]for f in ['direction','idx','src','click'])
def safe_write(name,rows):
    write(name+'.part',rows)
    (M/(name+'.part')).replace(M/name)
def supplement(a,s,dt,files):
    if any(z['method']=='scale' for z in files):return
    tracename=f'trace_{a}_{s}.csv'
    records=[r for r in read(M/tracename)if r['method']!='scale']
    lookup={(key(z),z['method']):z for z in records}
    out=[];decision={};decisionrows=[]
    for r in [z for z in records if z['method']=='adaptive']:
        seed=int(r['seed']);q=key(r)
        g=int(dt.stats[seed,0]) if seed>=0 else 0
        l,x,second=map(int,[r['first_n'],r['first_admitted'],r['second']])
        passes=bool(second or (x>0 and 2*x>=max(l,l+g-x)))
        chosen='adaptive' if passes else 'same'
        expected=dt.click(seed,chosen)
        ids,ends,reads=dt.click(seed,'scale');t=dt.trace()
        assert np.array_equal(ids,expected[0]) and np.array_equal(ends,expected[1]) and reads==expected[2]
        assert int(lookup[q,chosen]['hash'])==fnv(ids)
        decision[q]=chosen
        out.append({**r,'method':'scale','n':len(ids),'hash':fnv(ids),'reads':reads,**t})
        decisionrows.append(dict(arm=a,scene=s,**{f:r[f]for f in ('direction','src','idx','click','seed','first_admitted','first_n','second')},estimated=g,overlap=x/max(l,l+g-x,1),selected=chosen))
    safe_write(f'decisions_{a}_{s}.csv',decisionrows)
    generated=[]
    for z in files:
        chosen=decision[key(z)]
        if z['method']!=chosen:continue
        generated.append(dict(z,method='scale'))
        if z['click']=='0' and z['direction']=='A':
            p=W/'masks'/a/(s+'_'+z['idx']+'_'+z['view']+'.npz')
            d=dict(np.load(p));d['scale']=d[chosen]
            tmp=p.with_suffix('.part.npz');np.savez_compressed(tmp,**d);tmp.replace(p)
    assert len(generated)==sum(z['method']=='adaptive' for z in files)
    safe_write(tracename,records+out)
    safe_write(f'results_{a}_{s}.csv',files+generated)
    files.extend(generated)
def measure(a,s):
    files=read(M/f'results_{a}_{s}.csv')
    net,refs=networks(s,a,True)
    supplement(a,s,net,files)
    previous=[r for r in read(M/f'cpu_{a}_{s}.csv')if r['method']!='scale']
    basics={(key(r),r['method']):r for r in previous}
    fns={k:v.click for k,v in refs.items()}
    for k in ['same','short','three','carry','stop','window','adaptive','guarded','consensus','scale']:
        fns[k]=lambda seed,k=k:net.click(seed,k)
    valid={(key(z),z['method']):z for z in files if z['source']=='True'and int(z['seed'])>=0}
    queries=[q for (q,k)in valid if k=='same']
    rng=random.Random(78)
    trials=defaultdict(list);methods=list(fns);extra={}
    for rep in range(-1,13):
        rng.shuffle(queries)
        for q in queries:
            seed=int(valid[q,'same']['seed']);rng.shuffle(methods)
            for k in methods:
                fn=fns[k]
                start=time.perf_counter_ns();cpu=time.thread_time_ns()
                ids,ends,e=fn(seed)
                use=time.thread_time_ns()-cpu;t=time.perf_counter_ns()-start
                if rep<0:
                    x=valid[q,'same' if k=='relay'else k]
                    assert fnv(ids)==int(x['hash'])and len(ids)==int(x['n'])and len(ends)==int(x['waves'])
                    if k=='scale':
                        extras=dict(basics[q,'same'])
                        extras.update(method='scale',n=len(ids),hash=fnv(ids),reads=e,**net.trace());basics[q,k]=extras
                else:trials[q,k].append((use/1e6,t/1e6))
    out=[]
    for (q,k),samples in sorted(trials.items()):
        x=valid[q,'same'if k=='relay'else k]
        cpu,wall=np.median(samples,axis=0)
        obs=dict(cpu_ms=cpu,ms=wall,cpu_pct=100*cpu/wall)
        out.append(dict(arm=a,**{f:x[f]for f in ['scene','idx','name','direction','src','click','seed','n','reads','waves']},method=k,**obs))
        if (q,k)in basics:basics[q,k].update(obs)
    safe_write(f'cpu_{a}_{s}.csv',list(basics.values()))
    safe_write(f'bench_{a}_{s}.csv',out)
    print(s,a,len(queries),'OK',flush=True)
def summary(core):
    totals=[]
    for a in ['old','control','guided']:
        allrows=[z for s in SCENES for z in read(M/f'bench_{a}_{s}.csv')]
        for g in ['all',*SCENES]:
            for m in sorted({z['method']for z in allrows}):
                rows=[z for z in allrows if z['method']==m and (g=='all'or z['scene']==g)]
                v,cpu=[np.array([float(z[k])for z in rows])for k in ['ms','cpu_ms']]
                totals.append(dict(arm=a,group=g,method=m,n=len(v),ms=np.median(v),p95=np.percentile(v,95),avg_ms=v.mean(),cpu_ms=np.median(cpu),cpu_pct=100*cpu.sum()/v.sum(),reps=13,core=core))
    safe_write('bench_all.csv',totals)
    safe_write('matched_timing.csv',[{k:v for k,v in z.items()if k!='arm'}for z in totals if z['arm']=='guided'])
if __name__=='__main__':
    assert MODES[10]=='scale'
    core=10 if 10 in os.sched_getaffinity(0)else min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    todo=[(a,s)for a in ['old','control','guided']for s in SCENES]
    while todo:
        for a,s in list(todo):
            if (M/f'bench_{a}_{s}.csv').exists():todo.remove((a,s));continue
            cpu=M/f'cpu_{a}_{s}.csv'
            if not cpu.exists() or not any(r['method']=='consensus'for r in read(cpu)):continue
            if not (M/f'bench_{a}_{s}.csv').exists():measure(a,s);gc.collect()
            todo.remove((a,s))
        if todo:time.sleep(4)
    summary(core)
