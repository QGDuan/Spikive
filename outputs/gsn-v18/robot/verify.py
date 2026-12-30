"""Read-only verification of the original loader and both locked input cohorts."""
from pathlib import Path
import json,csv,hashlib
here=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for fn in ['protocol.json','protocol_static.json']:
    locked=json.loads((here/fn).read_bytes())
    for f,h in locked['sha'].items():
        assert sha(here/f)==h,(fn,f)
# The current development wrapper gained an optional decoder after pre-registration.
# Check exact compatibility of the default path while leaving all frozen files intact.
src=(here/'../studio/webfield.cjs').read_text()
if 'teacher,decoder=lib)' in src:
    assert src.count('teacher,decoder=lib)')==1 and src.count('decoder.makePure11(')==1
    src=src.replace('teacher,decoder=lib)','teacher)').replace('decoder.makePure11(','lib.makePure11(')
assert src.replace('return {f,net,picks,n:m.n}','return {f,net,picks,n:m.n,model}')==(here/'webfield.cjs').read_text()
plan=json.loads((here/'../eval/plan18.json').read_bytes())
rays=json.loads((here/'rays.json').read_bytes())
for key,file,ref in [('warm','dev18','dev_sha'),('measure','fresh18_rays','fresh_sha')]:
    f=here/('../eval/'+file+'.csv')
    assert sha(f)==plan[ref]
    with f.open(encoding='utf-8-sig')as h:rows=list(csv.DictReader(h))
    assert set(rays)==set(r['scene']for r in rows)
    for scene,group in rays.items():
        exp=[[int(r[k])for k in ('src','x','y')]for r in rows if r['scene']==scene]
        if key=='warm':exp=[exp[i*len(exp)//5]for i in range(5)]
        assert group[key]==exp
        assert len(set(map(tuple,group['warm']+group['measure'])))==len(group['measure'])+5
assert len(rays)==8 and sum(len(g['measure'])for g in rays.values())==300
print('Locked runtimes, original geometry code, decoder default path and 300 query inputs verified')
