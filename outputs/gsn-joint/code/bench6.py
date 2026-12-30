from joint6 import *
from table6 import read,write
import eval6,random,time,gc
def main():
 rows=read(HERE/'metrics/ids6.csv')
 methods=(*ARMS,'observed')
 result=[];batches=[]
 cpu=sorted(os.sched_getaffinity(0))
 rng=random.Random(61231)
 for sc in SCENES:
  net=Decoder(sc,threads=8)
  queries=eval6.tasks(sc);seeds=[x['seed'] for x in queries]
  rr={m:[z for z in rows if z['scene']==sc and z['method']==m]for m in methods}
  idx=[(m,i)for m in methods for i in range(len(seeds))]
  stats={k:[]for k in idx}
  try:
   os.sched_setaffinity(0,{cpu[6]})
   for rep in range(-1,11):
    rng.shuffle(idx)
    for m,i in idx:
     p=[seeds[i]]
     t=time.perf_counter_ns();u=time.thread_time_ns()
     v=net.clicks(p,m,threads=1)[0]
     u=time.thread_time_ns()-u;t=time.perf_counter_ns()-t
     assert digest(v)==rr[m][i]['sha256'],(m,sc,i)
     if rep>=0:stats[m,i].append((t/1e6,u/1e6))
  finally:os.sched_setaffinity(0,cpu)
  for m in methods:
   for i,z in enumerate(queries):
    w,c=np.array(stats[m,i]).T
    result.append(dict(**z,method=m,ms=np.median(w),total_ms=w.sum(),cpu_ms=c.sum(),cpu_pct=100*c.sum()/w.sum()))
  for step in range(-1,7):
   runs=[(m,k)for m in ['v5','observed']for k in (1,8)];rng.shuffle(runs)
   for m,k in runs:
    t=time.perf_counter_ns();x=net.clicks(seeds,m,threads=k);ms=(time.perf_counter_ns()-t)/1e6
    assert [digest(a)for a in x]==[r['sha256']for r in rr[m]]
    if step>=0:batches.append(dict(scene=sc,method=m,threads=k,trial=step,n=len(x),ms=ms))
  print(sc,'ok',flush=True);del net;gc.collect()
 write(HERE/'metrics/time6.csv',result);write(HERE/'metrics/batch6.csv',batches)
 costs=[]
 for m in methods:
  ok=[z for z in result if z['method']==m]
  assert len(ok)==402
  a,b=np.percentile([z['ms'] for z in ok],[50,95])
  out=dict(method=m,n=len(ok),p50=a,p95=b,cpu_pct=100*sum(r['cpu_ms']for r in ok)/sum(r['total_ms']for r in ok))
  for t in [1,8]:
   r=[sum(z['ms']for z in batches if z['method']==m and z['threads']==t and z['trial']==i)for i in range(7)]
   out[f'qps{t}']=402000/np.median(r)if r[0] else None
  costs.append(out);print(out)
 write(HERE/'metrics/cost6.csv',costs)
if __name__=='__main__':main()
