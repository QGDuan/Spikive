"""Replay real V5 clicks with and without parallelization. No GPU is used.

    source outputs/gsn-online/code/env5.sh
    "$py" "$b/code/batch5_bench.py" v5 horse
    "$py" "$b/code/batch5_bench.py" v5 all
"""
import argparse,csv,gc,hashlib,json,os,random,struct,time
from pathlib import Path

if __name__=='__main__':
    os.environ.update(OMP_WAIT_POLICY='PASSIVE',OMP_DYNAMIC='FALSE',
                      OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if hasattr(os,'sched_getaffinity'):
        available=sorted(os.sched_getaffinity(0))
        # Limit this benchmark only. Respect smaller inherited cpu sets.
        if len(available)>8:os.sched_setaffinity(0,available[8:16] if len(available)>=16 else available[:8])

import numpy as np
from batch5 import Batch5
from batch5_source import graph_files,load_pulse
from stage5 import OUT,SCENES,post
M=OUT/'metrics'
THREADS=(1,2,4,8)

def rows(path):
    with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def save(path,records):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='')as f:
        wr=csv.DictWriter(f,list(records[0]));wr.writeheader();wr.writerows(records)
    tmp.replace(path)
def fnv(ids):
    h=2166136261
    for i in np.sort(ids):h=((h^int(i))*16777619)&0xffffffff
    return h
def sequence(rows_):
    h=hashlib.sha256()
    for a,b,reads in rows_:
        h.update(struct.pack('<IIQ',len(a),len(b),int(reads)))
        h.update(a.tobytes());h.update(b.tobytes())
    return h.hexdigest()

def prompts(arm,sc):
    # Read fixed pixel coordinates only. Re-pick on this exact geometry.
    prev=OUT.parent/'gsn-adaptive/metrics'/f'results_guided_{sc}.csv'
    marks=[z for z in rows(prev)if z['method']=='same'and z['source']=='True']
    pixels={}
    with graph_files(arm,sc,picks_only=True)as path:
        for view in {z['src']for z in marks}:
            with np.load(path/'obs'/f'pick{view}.npz') as p:pixels[view]=p['ids']
    seeds=[int(pixels[z['src']][int(z['y']),int(z['x'])])for z in marks]
    return marks,seeds

def benchmark(arm,sc,repeats,memory):
    p=load_pulse(arm,sc)
    marks,seeds=prompts(arm,sc)
    assert len(seeds)>0
    reference=[];meta=[]
    for s in seeds:
        reference.append(p.click(s,'joint'))
        meta.append(p.trace())
    digest=sequence(reference)
    key=lambda z:tuple(z[k]for k in ('idx','direction','click','src'))
    ev=M/f'eval_{arm}_{sc}.csv'
    checks=0;clicks=[]
    expected={key(z):z for z in rows(ev) if z['method']=='joint' and z['source']=='True'} if ev.exists() else {}
    for i,(z,s,y) in enumerate(zip(marks,seeds,reference)):
        a,b,reads=y
        hashval=fnv(a)
        if expected:
            truth=expected[key(z)]
            assert (s,hashval,len(a),len(b),reads)==tuple(int(truth[k])for k in ('seed','hash','n','waves','reads'))
            checks+=1
        clicks.append(dict(scene=sc,arm=arm,query=i,**{k:z[k]for k in ('idx','direction','click','src','x','y')},
                    seed=s,hash=hashval,n=len(a),waves=len(b),reads=reads,sha256=sequence([y])))
    save(M/f'batch5_clicks_{arm}_{sc}.csv',clicks)
    # Keep one ready cache per configuration, never multiple active invocations.
    pool={t:Batch5(p,t,memory) for t in THREADS}
    run={0:lambda:[p.click(s,'joint') for s in seeds]}
    run.update({t:(lambda q=q:q.clicks(seeds)) for t,q in pool.items()})
    timings={t:[]for t in run}
    extra=[seeds[0],-1,seeds[-1],seeds[0],-1]
    extra_ref=[p.click(s,'joint')for s in extra]
    for t,q in pool.items():
        assert q.clicks([])==[] and q.trace()==[]
        for invalid in [(-2,),(p.n,),[2**32],np.array([1.5])]:
            try:q.clicks(invalid)
            except (TypeError,IndexError):pass
            else:raise AssertionError('accepted invalid seed vector')
        # Actual counter wrap and miss/duplicate cases.
        q._counter[:,0]=0xfffffffe
        assert sequence(q.clicks(extra))==sequence(extra_ref)
        streamed=list(q.chunks([-1]*(q.capacity+1)))
        assert len(streamed)==2 and sum(len(x)for x,_ in streamed)==q.capacity+1
        predicted=q.clicks(seeds)
        assert len(predicted)==len(seeds)
        assert q.trace()==meta and sequence(predicted)==digest
        for est,ref in zip(predicted,reference):
            assert np.array_equal(est[0],ref[0]) and np.array_equal(est[1],ref[1]) and est[2]==ref[2]
        assert q.workspace<=q.memory and 1<=q.used<=t
    # Warm each configuration, then interleave in deterministic shuffled order.
    for f in run.values():f()
    seq=list(run);rng=random.Random(20261222)
    raw=[]
    for rep in range(repeats):
        rng.shuffle(seq)
        for pos,t in enumerate(seq):
            f=run[t]
            cpu=time.process_time_ns();before=time.perf_counter_ns()
            got=f()
            elapsed=(time.perf_counter_ns()-before)*1e-6
            work=(time.process_time_ns()-cpu)*1e-6
            assert sequence(got)==digest
            if t:assert pool[t].trace()==meta
            del got
            timings[t].append((elapsed,work))
            raw.append(dict(scene=sc,arm=arm,repetition=rep,order=pos,requested=t,actual=pool[t].used if t else 1,
                       batch_ms=elapsed,cpu_ms=work,cores=work/elapsed))
    save(M/f'batch5_raw_{arm}_{sc}.csv',raw)
    med=lambda t:float(np.median(np.array(timings[t])[:,0]))
    report=[]
    for t in run:
        wall,cpu=np.array(timings[t]).T
        q=pool.get(t)
        row=dict(arm=arm,scene=sc,method='batch5' if t else 'pulse5_python',threads=t or 1,used=q.used if t else 1,
                  neurons=p.n,batch=len(seeds),valid=sum(s>=0 for s in seeds),repeats=repeats,
                  median_batch_ms=med(t),p95_batch_ms=float(np.percentile(wall,95)),
                  amortized_ms=med(t)/len(seeds),queries_per_s=1000.*len(seeds)/med(t),
                  speedup_vs_batch1=med(1)/med(t),speedup_vs_python=med(0)/med(t),
                  median_cpu_ms=float(np.median(cpu)),median_cores=float(np.median(cpu/wall)),
                  private_mib=q.private_bytes/(1<<20) if q else '',workspace_mib=q.workspace/(1<<20) if q else '',
                  capacity=q.capacity if q else '',fallbacks=q.fallback if q else '',digest=digest,
                  clicks_checked=len(seeds),projected_hash_checks=checks)
        report.append(row)
        print(f"{sc} {row['method']:<13} {t or 1}T {row['used']} active {len(seeds)} queries "
              f"{med(t):7.3f} ms {row['speedup_vs_batch1']:.2f}x vs 1T "
              f"{row['speedup_vs_python']:.2f}x vs Python {row['median_cores']:.2f} cores",flush=True)
    save(M/f'batch5_{arm}_{sc}.csv',report)
    (M/f'batch5_{arm}_{sc}.json').write_text(json.dumps(dict(scene=sc,arm=arm,verified_queries=len(seeds),
          hashes_from_eval=checks,ordered_outputs_sha256=digest,matching_trace=True,duplicates=True,
          misses=True,stamp_wrap=True,chunks=True,invalid_rejected=True,
          cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
          omp_wait=os.environ.get('OMP_WAIT_POLICY'),repeats=repeats,memory_mib=memory),indent=2)+'\n')
def aggregate(arm):
    records=[z for sc in SCENES if (M/f'batch5_{arm}_{sc}.csv').exists()for z in rows(M/f'batch5_{arm}_{sc}.csv')]
    if not records:return
    save(M/f'batch5_summary_{arm}.csv',records)
    def total(method,t):
        chosen=[r for r in records if r['method']==method and int(r['threads'])==t]
        return sum(float(r['median_batch_ms'])for r in chosen)
    ag=[]
    for t in [0,*THREADS]:
        name='batch5' if t else 'pulse5_python'
        used=[r for r in records if r['method']==name and int(r['threads'])==(t or 1)]
        n=sum(int(r['batch'])for r in used)
        ms=total(name,t or 1)
        ag.append(dict(arm=arm,method=name,threads=t or 1,scenes=len(used),clicks=n,
                  valid=sum(int(r['valid'])for r in used),sum_scene_medians_ms=ms,
                  queries_per_s=n*1000./ms,amortized_ms=ms/n,
                  speedup_vs_batch1=total('batch5',1)/ms,speedup_vs_python=total('pulse5_python',1)/ms))
    save(M/f'batch5_aggregate_{arm}.csv',ag)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('arm');ap.add_argument('scenes',nargs='+')
    ap.add_argument('--repeats',type=int,default=13)
    ap.add_argument('--memory-mib',type=int,default=512)
    args=ap.parse_args()
    if args.repeats<1:ap.error('repeats must be positive')
    scenes=SCENES if args.scenes==['all'] else args.scenes
    for sc in scenes:
        if sc not in SCENES:ap.error('unknown scene')
        if not post(args.arm,sc).with_suffix('.json').is_file():ap.error('scene graph not ready for '+sc)
        benchmark(args.arm,sc,args.repeats,args.memory_mib)
        gc.collect()
    aggregate(args.arm)
