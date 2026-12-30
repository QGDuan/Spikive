"""All timings include posterior, joint choice, scale propagation and readout.
Run from the workspace after sourcing outputs/gsn-online/code/env5.sh.

    "$py" "$b/code/scalebatch_bench.py" horse garden
    "$py" "$b/code/scalebatch_bench.py" all
"""
import argparse,gc,hashlib,json,os,random,resource,struct,time
if __name__=='__main__':
    os.environ.update(OMP_WAIT_POLICY='PASSIVE',OMP_DYNAMIC='FALSE',OMP_NUM_THREADS='8',
                      OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if hasattr(os,'sched_getaffinity'):
        a=sorted(os.sched_getaffinity(0))
        if len(a)>8:os.sched_setaffinity(0,a[8:16] if len(a)>=16 else a[:8])

import numpy as np
from batch5_bench import rows,save,fnv,prompts
from scalebatch import ScaleBatch5,reference_click,load_aligned
from stage5 import OUT,SCENES
from scalebatch_posterior import posterior
M=OUT/'metrics'
T=(1,2,4,8)
def digest(arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(struct.pack('<I',len(a)))
        h.update(a.tobytes())
    return h.hexdigest()
def key(z):return tuple(z[k]for k in ('idx','direction','click','src'))
def peak():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.
def one(sc,repeats,archive):
    p,c=load_aligned(sc,archive=archive)
    marks,seeds=prompts('v5',sc)
    # All thread counts use the same arrays. Never start several worker pools.
    b=ScaleBatch5(p,c,threads=8)
    labels=rows(M/f'aligned_{sc}.csv')
    expected={key(z):z for z in labels if z['source']=='True' and z['method']=='aligned_scale'}
    assert len(expected)==len(marks)==len(seeds)
    # Cold integrity test. Inference has no per-prompt answer cache.
    ok=[s for s in seeds if s>=0]
    probe=np.array([*ok,*np.random.default_rng(3192).integers(0,p.n,64)],dtype='i4')
    compact=posterior(c,probe)
    for i,seed in enumerate(probe):
        original=c.posterior(int(seed))
        for j in range(3):
            assert np.array_equal(original[j],compact[j][i]),(sc,int(seed),j)
    del compact
    ref=[];detail=[];clicks=[]
    for i,(z,seed) in enumerate(zip(marks,seeds)):
        y=reference_click(p,c,seed); trace=c.trace()
        gold=expected[key(z)]
        h=fnv(y)
        assert (int(gold['seed']),int(gold['n']),int(gold['hash']))==(seed,len(y),h)
        ref.append(y);detail.append(trace)
        clicks.append(dict(scene=sc,query=i,**{k:z[k]for k in ('idx','direction','click','src','x','y')},
                      seed=seed,n=len(y),hash=h,ordered_sha256=digest([y]),route=trace.get('route','miss'),
                      base=trace.get('base_n',0),conditional=trace.get('candidate_n',0),bits=trace.get('bits',0)))
    stamp=digest(ref)
    save(M/f'scalebatch_clicks_{sc}.csv',clicks)
    extra=[seeds[0],-1,seeds[-1],seeds[0],-1]
    extra_ref=digest([reference_click(p,c,s) for s in extra])
    run={0:lambda:[reference_click(p,c,s) for s in seeds]}
    run.update({t:lambda count=t:b.clicks(seeds,threads=count) for t in T})
    assert b.clicks([])==[] and b.trace()==[]
    for invalid in [[-2],[p.n],[2**32],[.5]]:
        try:b.clicks(invalid)
        except (IndexError,TypeError):pass
        else:raise AssertionError('invalid seed accepted')
    for t in T:
        b._stamps[:,0]=0xfffffffe
        assert digest(b.clicks(extra,threads=t))==extra_ref
        y=run[t]()
        assert len(y)==len(ref) and all(np.array_equal(a,d)for a,d in zip(y,ref))
        assert b.trace()==detail and digest(y)==stamp
    # One complete warm call then shuffled interleaved trials.
    for f in run.values():f()
    raw=[];order=list(run);rng=random.Random(37411)
    for rep in range(repeats):
        rng.shuffle(order)
        for slot,t in enumerate(order):
            f=run[t]
            cpu=time.process_time_ns();start=time.perf_counter_ns()
            y=f()
            ms=(time.perf_counter_ns()-start)*1e-6; work=(time.process_time_ns()-cpu)*1e-6
            assert digest(y)==stamp and (not t or b.trace()==detail)
            raw.append(dict(scene=sc,iteration=rep,order=slot,requested=t,used=b.used if t else 1,
                         batch_ms=ms,cpu_ms=work,cpu_cores=work/ms,fallbacks=b.fallback if t else 0))
            del y
    save(M/f'scalebatch_raw_{sc}.csv',raw)
    def vals(t,k):return np.array([r[k]for r in raw if r['requested']==t])
    def median(t):return float(np.median(vals(t,'batch_ms')))
    summary=[]
    for t in run:
        wall=vals(t,'batch_ms');lat=median(t)
        method='scalebatch' if t else 'python'
        info=dict(scene=sc,method=method,threads=t or 1,active=int(vals(t,'used').max()),
              prompts=len(seeds),valid=sum(s>=0 for s in seeds),conditional=sum(z.get('route')=='conditional' for z in detail),
              repetitions=repeats,median_batch_ms=lat,p95_batch_ms=float(np.percentile(wall,95)),
              median_cpu_ms=float(np.median(vals(t,'cpu_ms'))),median_cores=float(np.median(vals(t,'cpu_cores'))),
              amortized_ms=lat/len(seeds),queries_per_s=1000*len(seeds)/lat,
              speedup_vs_batch1=median(1)/lat,speedup_vs_python=median(0)/lat,
              numeric_fallbacks=int(vals(t,'fallbacks').sum()),ordered_sha256=stamp)
        summary.append(info)
        print(f"{sc} {method:10s} {info['threads']}T {len(seeds)} queries {lat:.3f} ms "
              f"{info['speedup_vs_batch1']:.2f}x vs batch1, {info['speedup_vs_python']:.2f}x vs Python, "
              f"{info['median_cores']:.2f} cores",flush=True)
    assert peak()<1900,peak()
    qa=dict(scene=sc,queries=len(seeds),matched_eval=len(expected),matched_trace=True,ordered_sha256=stamp,
            n=p.n,capacity=b.capacity,private_mib=b.private_bytes/(1<<20),workspace_mib=b.workspace/(1<<20),
            peak_process_mib=peak(),affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
            posterior_verified=len(probe),calibrated_sha256=hashlib.sha256(p.model).hexdigest(),repeats=repeats,misses=True,
            duplicates=True,wraparound=True,invalid_rejected=True,force_archive=archive)
    (M/f'scalebatch_{sc}.json').write_text(json.dumps(qa,indent=2)+'\n')
    save(M/f'scalebatch_{sc}.csv',summary)

def aggregate(complete=False):
    records=[r for sc in SCENES if (M/f'scalebatch_{sc}.csv').is_file() for r in rows(M/f'scalebatch_{sc}.csv')]
    if not records:return
    save(M/'scalebatch_summary.csv',records)
    def group(t):return [z for z in records if z['method']==('scalebatch'if t else 'python')and int(z['threads'])==(t or 1)]
    def total(t):return sum(float(r['median_batch_ms'])for r in group(t))
    stats=[]
    for t in [0,*T]:
        g=group(t);ms=total(t);n=sum(int(r['prompts'])for r in g)
        if complete:assert len(g)==8 and n==402
        stats.append(dict(method=g[0]['method'],threads=t or 1,scenes=len(g),queries=n,
                  valid=sum(int(r['valid'])for r in g),conditional=sum(int(r['conditional'])for r in g),
                  sum_scene_medians_ms=ms,queries_per_s=1000*n/ms,amortized_ms=ms/n,
                  speedup_vs_batch1=total(1)/ms,speedup_vs_python=total(0)/ms))
    save(M/'scalebatch_aggregate.csv',stats)
    print('aggregate',stats[-1],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scenes',nargs='+')
    ap.add_argument('--archive',action='store_true',help='force ZIP graph and feature restore')
    ap.add_argument('--repeats',type=int,default=13)
    args=ap.parse_args()
    if args.repeats<=0:ap.error('positive --repeats required')
    all_scenes=args.scenes==['all']
    wanted=SCENES if all_scenes else args.scenes
    for sc in wanted:
        if sc not in SCENES:ap.error('unknown scene')
        for path in [OUT/f'models/aligned_{sc}.json',M/f'aligned_{sc}.csv']:
            if not path.is_file():ap.error(f'missing aligned artifact {path}')
        one(sc,args.repeats,args.archive)
        gc.collect()
    aggregate(all_scenes)
