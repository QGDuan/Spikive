"""End-to-end numerical reproducibility for the original scan97 physical stimulus."""
from run import *
import csv
rows=[]
for t in (sys.argv[1:] or ['sam1','sam2','dinov3','radio']):
 key='scan97_'+t;d=R/'old'/key
 inp=SEED/(key+'_U14.json')
 subprocess.run(['node',Z/'reference.cjs','scan97',t,'U14',d,inp],check=True)
 check=json.loads((Z/'checks'/(key+'_reference.json')).read_text())
 drift=json.loads((d/'drift.json').read_text())
 out=json.loads((d/'U14.json').read_text())
 with np.load(OUT/(key+'_U14.npz'))as z:
  g=np.fromfile(d/'U14.bin','<i4');exact=0;xor=0;start=0
  for u,v,row in zip(z['offsets'][:-1],z['offsets'][1:],out['rec'],strict=True):
   a=z['ids'][u:v];b=g[start:start+row['N']];start+=len(b)
   exact+=int(np.array_equal(a,b));xor+=len(np.setxor1d(a,b))
  assert start==len(g)
  rows.append(dict(teacher=t,feature=check['old_match']['feature'],addresses=check['old_match']['idx'],time=check['old_match']['time'],end=check['old_match']['end'],queries=len(out['rec']),exact=exact,symmetric_difference=xor,**drift))
 print(rows[-1])
if len(rows)==4:
 with (Z/'checks/reference.csv').open('w')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
