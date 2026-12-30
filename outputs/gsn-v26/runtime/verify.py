"""Exercise calibrated picking, resident decode and ID export on the full fixed ninety-point registry."""
from query import *
import resource
assert len(os.sched_getaffinity(0))==1
rows=[];startup=[]
for s,t in TAGS:
 tag=f'{s}_{t}'
 known=[r for r in csv.DictReader((R/'judge/seeds.csv').open(encoding='utf-8-sig'))if(r['scene'],r['teacher'])==(s,t)]
 known.sort(key=lambda r:int(r['q']))
 with Scene(s,t) as session:
  startup.append(dict(tag=tag,ms=session.setup_ms))
  for rnd in range(-3,7):
   for q in range(len(known)):
    k=(q+rnd+3)%len(known);r=known[k]
    x=session.click(*[int(r[c])for c in ('src','x','y')])
    assert int(r['seed'])==x['seed']
    if rnd>=0:
     rows.append(dict(tag=tag,q=k,rep=rnd,digest=sha(x.pop('ids')),**x))
 print(tag,len(known),flush=True)
print('Peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
for name,values in [('replay',rows),('loads',startup)]:
 with (P/f'{name}.csv').open('w')as fd:
  w=csv.DictWriter(fd,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
assert len(rows)==2520
