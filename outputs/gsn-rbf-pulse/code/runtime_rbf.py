"""Single-thread warm CPU query benchmark. The clicked GS ID is already known."""
import time,random,os,platform,zlib,sys
from collections import defaultdict
from rbf_engine import Packed
from score_rbf import *
from relay_engine import Relay,TESTS
from focus_engine import Focus,OPTIONS
from compact import compile_edges,Decoder
from pulse import Network
def measure(reps=11):
    rng=random.Random(56)
    results=[];sizes=[]
    tests=list(cases(False));fn=native()
    for sc in SCENES:
        p=RUN/'scenes'/sc
        m=OUT/'models'
        C=FastReadout(sc,fn)
        P=weights(json.loads((LAB/'metrics/gates.json').read_text()),'pulse',sc)
        pulse=engine(p/'extended/ray_instant_snn.npz')
        near=engine(p/'extended/near_instant_snn.npz')
        old=Decoder(*compile_edges(*pulse.arr))
        def original(s):
            local,ends,reads=pulse.click(s)
            return pick(local,C.predict(s),P)[0],[],reads
        net=Packed(m/f'{sc}_rbf.bin')
        cond=Focus(sc,*OPTIONS['focus'])
        cond.export(m/f'{sc}_focus.npz')
        relay=Relay(sc,*TESTS['relay'])
        calls=dict(pulse=pulse.click,near=near.click,packed=old.click,pulse_gate=original,rbf=net.click,focus=cond.click,relay=relay.click)
        order=list(calls)
        def size(name):return (m/f'{sc}_{name}.bin').stat().st_size
        size0=sum(k.nbytes for k in pulse.arr)
        n=net.n
        sizes.append(dict(scene=sc,n=n,edges=len(net.edge),relay_edges=len(relay.remote.edge),pulse=size0,near=sum(a.nbytes for a in near.arr),packed=old.row.nbytes+old.edge.nbytes,
            full_field=n*94,rbf=size('rbf'),focus=size('rbf')+sum(v.nbytes for v in [cond.index,cond.r,cond.c,cond.xyz]),
            relay=size('rbf')+size('relay')+size('stats')+size('trust')+len(C.buf)+relay.params.nbytes,
            pulse_gate=size0+len(C.buf)+relay.params.nbytes,raw_table=len(C.buf),zip_table=(LAB/'tokens'/f'{sc}.bin').stat().st_size,
            focus_sources=len(cond.r),focus_extra=size('rbf')+sum(v.nbytes for v in [cond.index,cond.r,cond.c])))
        queries=[z for z in tests if z['scene']==sc and z['seed']>=0]
        raw=[defaultdict(list) for _ in queries]
        # warmups cover each method, then randomize turns to avoid favoring hot seeds
        for rep in range(-1,reps):
            items=list(range(len(queries)));rng.shuffle(items)
            for i in items:
                s=queries[i]['seed'];rng.shuffle(order)
                for k in order:
                    f=calls[k]
                    a=time.perf_counter_ns();b=time.thread_time_ns()
                    r=f(s)
                    dt=time.thread_time_ns()-b;wall=time.perf_counter_ns()-a
                    if rep>=0:raw[i][k].append((wall*1e-6,dt*1e-6))
        for z,q in zip(queries,raw):
            for k in calls:
                ids,ends,reads=calls[k](z['seed'])
                if k=='packed':assert np.array_equal(np.sort(ids),np.sort(pulse.click(z['seed'])[0]))
                w,c=np.median(q[k],axis=0)
                results.append(dict(**z,method=k,ms=w,cpu_ms=c,cpu_pct=100*c/w,n=len(ids),waves=len(ends),reads=reads,
                                    hash=fnv(ids),second=int(relay.meta[0]>0) if k=='relay' else '',
                                    checks=int(relay.meta[3]) if k=='relay' else ''))
        print(sc,len(queries),'timed',flush=True)
    save(METRICS/'cpu.csv',results);save(METRICS/'bytes.csv',sizes)
    summary=[]
    for g in ['all','A','centers','scan24','scan97',*PAIRS]:
        for k in calls:
            rows=[r for r in results if r['method']==k and (g=='all' or g==r['scene'] or (g=='A' and r['direction']=='A') or (g=='centers' and r['direction']=='A' and r['scene'] in PAIRS and r['click']==0))]
            ms=np.array([v['ms'] for v in rows]);c=np.array([v['cpu_ms'] for v in rows])
            summary.append(dict(group=g,method=k,n=len(rows),median=np.median(ms),p95=np.percentile(ms,95),mean=ms.mean(),cpu_ms=np.median(c),cpu_pct=100*c.sum()/ms.sum(),bytes_per_gs=sum(z[k] for z in sizes if g in ('all','A','centers',z['scene']))/sum(z['n'] for z in sizes if g in ('all','A','centers',z['scene']))))
    save(METRICS/'cpu_summary.csv',summary)
    print(*summary[:7],sep='\n')
if __name__=='__main__':measure(int(sys.argv[1]) if sys.argv[1:] else 11)
