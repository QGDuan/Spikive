"""Confirm the full interaction path, including picking, but excluding remapping to a display."""
from query import *
import resource
startups=[];times=[]
assert len(os.sched_getaffinity(0))==1
with (Z/'judge/seeds.csv').open(encoding='utf-8-sig')as f:seeds=list(csv.DictReader(f))
for s in SCENES:
 rows=sorted((r for r in seeds if r['scene']==s),key=lambda r:int(r['q']))
 ev=read(Z/f'events/{s}_sam2_Dual.json')['out']
 with Scene(s)as m:
    startups.append(dict(scene=s,load_ms=m.setup_ms))
    for rd in range(-3,7):
        for j in range(len(rows)):
            k=(rd+j+3)%len(rows);r=rows[k]
            c0=time.process_time_ns();v=m.click(int(r['src']),int(r['x']),int(r['y']))
            cpu=(time.process_time_ns()-c0)*1e-6
            assert v['seed']==int(r['seed'])and sha(v.pop('ids'))==ev[k]['ids']
            assert all(v[key]==ev[k][key] for key in keys)
            if rd>=0:times.append(dict(scene=s,q=k,rep=rd,cpu_ms=cpu,**v))
    print(s,len(rows),flush=True)
for path,batch in [('loads',startups),('replay',times)]:
 with (P/(path+'.csv')).open('w')as f:
    w=csv.DictWriter(f,fieldnames=list(batch[0]));w.writeheader();w.writerows(batch)
assert len(times)==7*len(seeds)
def pct(v):return np.round(np.percentile(v,[50,95,99,100]),5).tolist()
summary=dict(cpu=next(iter(os.sched_getaffinity(0))),count=len(seeds),calls=len(times),peak_MiB=resource.getrusage(0).ru_maxrss/1024,
 load=pct([x['load_ms']for x in startups]),over100=int(sum(d['total_ms']>100 for d in times)))
for key in ('cpu_ms','ms','pick_ms','total_ms'):
 summary[key]=pct([np.median([t[key]for t in times if t['scene']==r['scene'] and t['q']==int(r['q'])])for r in seeds])
print(summary)
save(P/'summary.json',summary)
