"""CPU-only incremental build. Start before the four independent branches finish."""
from w10graph import *
import subprocess
from concurrent.futures import wait,FIRST_COMPLETED
root=V/'models/general10'
branch=os.getenv('W10_BRANCH','locrep')
folder=os.getenv('W10_DEST',branch)
def recipe(t):
 return ('local','native')if t in ('sam1','sam2')else (branch,branch)
def ready(sc):
 hold='room_lounge'if sc in ('lounge','room')else sc
 return all((root/recipe(t)[0]/t/hold/'reliability.json').exists()for t in TEACHERS)
def pose_ready(sc):
 return all((T/f'delta/{sc}-{t}.proof.json').is_file()for t in TEACHERS)
def scene(sc,task):
 start=time.monotonic()
 if task=='pack':
  for t in TEACHERS:
   key,name=recipe(t)
   if key=='local'and folder!='locrep'and (T/f'locrep/{sc}-{t}.json').is_file():
    # Same within-teacher frozen field and exact same held-out module.
    root=T/'locrep';spec=f'{sc}-{t}.json'
    (T/folder).mkdir(exist_ok=True)
    for p in [spec,*json.loads((root/spec).read_text())['parts']]:
     dst=T/folder/p
     if not dst.exists():os.link(root/p,dst)
   else:teacher(sc,t,key,'local',name,folder)
 else:
  tag=os.getenv('W10_TAG_'+task,task)
  env=dict(os.environ,W10_MODEL=folder,W10_POLICY='S',W10_TAG=tag)
  if task=='Q':env['W10_EXACT_GEO']='1'
  else:env.update(W10_GEOMETRY='safe',W10_PATCH='1',W10_PICK='rgb')
  subprocess.run(['node','code/w10bench.cjs',sc],env=env,check=True,cwd=V)
 print(sc,task,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
 limit=int(os.environ.get('W10_JOBS','2'));active={};done=set()
 tasks=sys.argv[1:]or ['pack','Q','U']
 with ProcessPoolExecutor(limit)as pool:
  while len(done)<len(SCENES)*len(tasks):
   for k in [k for k,f in active.items()if f.done()]:
    active.pop(k).result();done.add(k)
   for step in tasks:
    for sc in SCENES:
     job=(sc,step)
     if job in active or job in done or len(active)>=limit:continue
     if step=='pack':
      if not ready(sc):continue
     elif 'pack'in tasks and(sc,'pack')not in done:continue
     if step=='U'and not pose_ready(sc):continue
     active[job]=pool.submit(scene,*job)
   if active:wait(list(active.values()),timeout=3,return_when=FIRST_COMPLETED)
   elif len(done)<len(SCENES)*len(tasks):time.sleep(3)
