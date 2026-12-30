from w10base import *
import subprocess
def test(group):
 rows=[]
 with subprocess.Popen(['node','code/w10weight.cjs',*group],stdout=subprocess.PIPE,text=True,cwd=V)as p:
  for line in p.stdout:
   r=json.loads(line)
   rows.append(r);print(r['scene'],r['teacher'],r['kind'],r['exact_source_graph'],round(r['mean_abs'],8),flush=True)
 assert p.returncode==0
 return rows
with ProcessPoolExecutor(max_workers=2)as pool:rows=[row for group in pool.map(test,[SCENES[::2],SCENES[1::2]])for row in group]
assert len(rows)==64
write('w10weights',rows)
for kind in ['local','relay']:
 a=[r for r in rows if r['kind']==kind]
 n=sum(r['edges']for r in a)
 print(kind,n,sum(r['different_weights']for r in a),sum(r['total_abs_codes']for r in a)/n/4095,sum(r['exact_source_graph']for r in a))
