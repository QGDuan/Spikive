"""Lock only camera inputs and warm-up rays. There are no training steps in this package."""
from pathlib import Path
from datetime import datetime
import csv,hashlib,json,subprocess
here=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):
    with f.open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))
def save(f,x):
    b=(json.dumps(x,indent=1,ensure_ascii=False)+'\n').encode()
    if f.exists():assert b==f.read_bytes()
    else:f.write_bytes(b)
plan=json.loads((here/'../eval/plan18.json').read_bytes());rays={}
for key,file,ref in [('warm','dev18','dev_sha'),('measure','fresh18_rays','fresh_sha')]:
    f=here/('../eval/'+file+'.csv')
    assert sha(f)==plan[ref]
    for r in read(f):rays.setdefault(r['scene'],{}).setdefault(key,[]).append([int(r[k])for k in ('src','x','y')])
assert len(rays)==8 and sum(len(g['measure'])for g in rays.values())==300
for k,v in rays.items():
    warm=v['warm'];v['warm']=[warm[i*len(warm)//5]for i in range(5)]
    assert len(set(map(tuple,v['measure']+v['warm'])))==len(v['measure'])+5
save(here/'rays.json',rays)
files=['webfield.cjs','index.cjs','picker.cpp','picker.node','bench.cjs','build.sh','prepare.py','rays.json','../ray/boot12.js','../ray/decode12.js','../ray/inference18.js','../ray/heads18.js','../eval/plan18.json']
assert (here/'webfield.cjs').read_text()==(here/'../studio/webfield.cjs').read_text().replace('return {f,net,picks,n:m.n}','return {f,net,picks,n:m.n,model}')
dest=here/'protocol.json'
spec=dict(when=json.loads(dest.read_bytes())['when']if dest.exists()else datetime.now().astimezone().isoformat(timespec='seconds'),compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
    teachers=['sam1','sam2','dinov3','radio'],modes=['source','web','reference'],
    main='source',scope='W14 compressed propagation and 159 classes, exact native U14 optical geometry. web uses the same field with web geometry. reference is a fixed-view ID lookup only.',
    timing='One Node process, serial queries. Each mode gets an independently loaded model. Rotate order per field. Five V17 warmup queries then all locked V18 points once. No retry, dropped samples or learning. Whole time from immediately before API call until result returns.',
    budget_ms=100,statistics=['p50','p95','p99','max','count > 100 ms'],
    limitations='Host desktop CPU; excludes image acquisition, pose estimation, setup, serialization, transport, UI and robot control.',
    sha={name:sha(here/name)for name in files})
save(dest,spec)
