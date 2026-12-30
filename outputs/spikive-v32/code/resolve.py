import json,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
T=Path(__file__).resolve().parents[1];V=T.parent/'spikive-v31'
read=lambda p:json.loads(p.read_text())
tag=sys.argv[1];j=T/'judge'/('' if tag=='main' else tag)
dest=T/'metrics'/f'{tag}-picks';dest.mkdir(exist_ok=True)
rays,old,new=[read(j/f'{k}.json') for k in ('rays','seeds','new-seeds')]
def check(s):
 def run(arm):
    x=dict(scene=s,arm=arm,rays=rays[s],verify=True)
    return json.loads(subprocess.check_output(['node',str(V/'raypick/receptor.cjs')],input=json.dumps(x).encode()))
 a,b=run('old'),run('color')
 assert [v['peak']for v in a['picks']]==old[s] and [v['id']for v in b['picks']]==new[s] and min(new[s])>=0,s
 (dest/f'{s}.json').write_text(json.dumps(dict(before=a,after=b)))
 print(s,len(new[s]),sum(i!=k for i,k in zip(old[s],new[s])),flush=True)
with ThreadPoolExecutor(3)as pool:list(pool.map(check,rays))

