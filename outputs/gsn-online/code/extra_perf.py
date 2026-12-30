"""Focus scenes. Confirm IDs on all prompts, time extra source prompts."""
from stage5 import OUT
from perf5 import source,key,save
from batch5_source import load_pulse
from scalebatch import _features,ScaleBatch5
from batch5 import Batch5
from eval5 import fnv
import numpy as np,time,random,sys,os,gc
M=OUT/'metrics'
def timing(sc,arm):
    p=load_pulse(arm,sc,archive=True)
    f=_features(sc,p,archive=True,arm=arm)
    _=f.views
    methods={'joint':lambda s:p.click(s)[0],'relative':lambda s:f.click(s,base=p.click(s)[0],direct=False)['relative']}
    src=source(M/f'eval_{arm}_{sc}.csv')+source(M/f'relative_{arm}_{sc}.csv')
    checks=0
    for name in methods:
        queries=[z for z in src if z['method']==name]
        seeds=[int(r['seed'])for r in queries]
        engine=Batch5(p,threads=4) if name=='joint'else ScaleBatch5(p,f,threads=4)
        preds=engine.clicks(seeds)
        for z,ids in zip(queries,preds):
            if name=='joint':ids=ids[0]
            assert (len(ids),fnv(ids))==(int(z['n']),int(z['hash']))
            checks+=1
        del engine,preds
    rows=[z for z in src if z['method'] in methods and int(z['seed'])>=0 and z['click']=='0' and z['direction']=='A']
    rep=11
    log=[[]for z in rows];indices=list(range(len(rows)))
    rng=random.Random(219)
    for j in range(-1,rep):
        rng.shuffle(indices)
        for i in indices:
            z=rows[i];fn=methods[z['method']];s=int(z['seed'])
            t=time.perf_counter_ns();u=time.thread_time_ns();ids=fn(s);u=time.thread_time_ns()-u;t=time.perf_counter_ns()-t
            assert (len(ids),fnv(ids))==(int(z['n']),int(z['hash']))
            if j>=0:log[i].append((t*1e-6,u*1e-6))
    output=[]
    for z,d in zip(rows,log):
        x,y=np.asarray(d).T
        rec={k:z[k] for k in ('scene','idx','direction','click','src','seed','name','size','n','hash')}
        rec.update(method=arm+'.'+z['method'],ms=float(np.median(x)),cpu_ms=float(np.median(y)),reps=rep,
            sum_wall_ms=x.sum(),sum_cpu_ms=y.sum(),cpu_pct=100*y.sum()/x.sum(),verified_queries=checks)
        output.append(rec)
    print(sc,arm,len(output),checks,flush=True)
    save(M/f'extra_perf_{arm}_{sc}.csv',output)
if __name__=='__main__':
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:6]))
    for sc in ['horse','garden']:
        for arm in ('key','geo','mass','input'):
            if (OUT/f'checkpoints/{arm}/{sc}.zip').is_file()and (M/f'relative_{arm}_{sc}.csv').is_file():
                timing(sc,arm);gc.collect()
