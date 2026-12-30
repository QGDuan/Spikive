"""Alternating single and multi-click cost of the deployed CPU kernel, preserving ordered IDs."""
from stage5 import OUT,SCENES
from scalebatch import ScaleBatch5
from perf5 import save
import os,csv,hashlib,time,gc,random
import numpy as np
M=OUT/'metrics'
ARMS=('uniform','relief')
def read(f):
    with f.open(encoding='utf-8-sig')as fd:return list(csv.DictReader(fd))
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def main():
    refs={a:read(M/f'archive_replay_{a}.csv')for a in ARMS}
    assert all(len(x)==402 for x in refs.values())
    gen=random.Random(31);single=[];batches=[]
    cpu=sorted(os.sched_getaffinity(0))
    for sc in SCENES:
        qs={a:[x for x in refs[a]if x['scene']==sc]for a in ARMS}
        assert all(all(x[k]==y[k] for k in ['idx','src','x','y','direction','click']) for x,y in zip(*qs.values()))
        es={a:ScaleBatch5.from_scene(sc,threads=8,archive=True,arm=q[0]['arm'],gate='shared')for a,q in qs.items()}
        seeds={a:[int(x['seed'])for x in q]for a,q in qs.items()}
        n=len(qs['relief'])
        assert n==len(qs['uniform'])
        order=list(range(n))
        samples={a:[[] for _ in order]for a in ARMS}
        try:
            os.sched_setaffinity(0,{cpu[7]})
            for r in range(-1,11):
                gen.shuffle(order)
                for i in order:
                    for a in ARMS[::1 if (r+i)%2==0 else -1]:
                        q=qs[a][i];engine=es[a];key=[seeds[a][i]]
                        w=time.perf_counter_ns();t=time.thread_time_ns()
                        y=engine.clicks(key,threads=1)[0]
                        t=time.thread_time_ns()-t;w=time.perf_counter_ns()-w
                        assert digest(y)==q['sha256']
                        if r>=0:samples[a][i].append((w*1e-6,t*1e-6))
        finally:os.sched_setaffinity(0,cpu)
        for a in ARMS:
            for i,q in enumerate(qs[a]):
                w,t=np.array(samples[a][i]).T
                single.append(dict(arm=a,**{k:q[k]for k in ('scene','idx','direction','click','src','seed','n')},both=int(all(seeds[h][i]>=0 for h in ARMS)),ms=np.median(w),total=w.sum(),cpu=t.sum()))
        for r in range(-1,7):
            opts=[(a,k)for a in ARMS for k in [1,8]];gen.shuffle(opts)
            for a,k in opts:
                engine=es[a]
                t=time.perf_counter_ns();ys=engine.clicks(seeds[a],threads=k);ms=(time.perf_counter_ns()-t)*1e-6
                assert [digest(y)for y in ys]==[q['sha256']for q in qs[a]]
                if r>=0:batches.append(dict(arm=a,scene=sc,rep=r,threads=k,used=engine.used,n=n,ms=ms))
        print(sc,n,flush=True)
        del engine,es;gc.collect()
    save(M/'paired5_single.csv',single);save(M/'paired5_batch.csv',batches)
    out=[]
    for a in ARMS:
        for subset in ('hit','both'):
            v=[x for x in single if x['arm']==a and (int(x['seed'])>=0 if subset=='hit'else x['both'])]
            ms=np.array([x['ms'] for x in v])
            r=dict(arm=a,subset=subset,n=len(v),median=np.median(ms),p95=np.percentile(ms,95),pct=100*sum(x['cpu']for x in v)/sum(x['total']for x in v))
            for k in (1,8):
                mt=[sum(x['ms']for x in batches if x['rep']==rep and x['arm']==a and x['threads']==k)for rep in range(7)]
                r[f'full_qps{k}']=402000/np.median(mt)
            r['gain']=r['full_qps8']/r['full_qps1']
            out.append(r);print(r)
    save(M/'paired5_cost.csv',out)
if __name__=='__main__':main()
