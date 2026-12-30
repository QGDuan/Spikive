"""V35 train-time paths and a uniform V14 schedule on the V34 camera calibration."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import os,sys,json,hashlib,numpy as np
Q=Path(__file__).resolve().parents[1];O=Q.parent
H=O/'gsn-v34';U=O/'gsn-v29/upgrade';W=O/'gsn-v14';X=O/'gsn-v12';V13=O/'gsn-v13'
B35=Path((_sp_data + '/gsn-v35'));K=B35/os.environ.get('GSN35_FAMILY','fit')
M=Q/'metrics' if K.name=='fit' else Q/'metrics'/K.name
def js(p):return json.loads(p.read_bytes())
def save(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix(p.suffix+'.partial')
    t.write_text(json.dumps(d,indent=1,allow_nan=False,ensure_ascii=False)+'\n');t.replace(p)
def digest(a):return hashlib.sha256(a if isinstance(a,bytes) else np.ascontiguousarray(a)).hexdigest()
def root(s):return H/'current'/s
def plan35():
    previous=js(U/'w14/plan.json')
    configs={}
    for s,b in previous.items():
        c=js(root(s)/'input.json');ids=list(b['train'])
        assert set(ids)<=set(c['train'])and len(ids)==len(set(ids))
        # Fixed budget: fill any missing camera slots by farthest acquisition rank, train only.
        order=sorted(c['train'],key=lambda i:c['cameras'][str(i)]['name'])
        rank={v:i for i,v in enumerate(order)}
        while len(ids)<15:
            ids.append(max(order,key=lambda v:min(abs(rank[v]-rank[j])for j in ids)))
        assert len(ids)==15 and not set(ids)&set(c['held']+c['unused'])
        configs[s]=dict(train=ids,test=c['held']+c['unused'],files={str(i):str(i)+'.png'for i in ids})
    assert len(configs)==20
    return configs
plan=plan35()
priority=['d_Horse','d_scan97','d_Truck','d_bonsai','d_dtu_24','d_room','d_garden']
scenes=priority+[s for s in plan if s not in priority]
def activate():
    sys.path.insert(0,str(H/'code'))
    import base34 as b
    b.settings()
    return b
def inputs(b,s):
    a=s[2:];ids=plan[s]['train'];source=js(root(s)/'input.json')
    if a in b.order:
        _,spec=b.op.prepare(a,True)
        def fetch(i):return b.op.sensor(a,spec[i],source['max_width'])
    else:
        p,c=b.op.read_plan(a);data=b.op.calibrated(a,c,p,ids)
        def fetch(i):return data[i][1:]
    with b.ThreadPoolExecutor(max_workers=3)as workers:
        for i,(rgb,c)in zip(ids,workers.map(fetch,ids)):
            golden=source['cameras'][str(i)]
            assert all(c[k]==golden[k]for k in ('K','size','R','T','view')) and digest(rgb)==golden['rgb_sha']
            yield i,rgb,c
if __name__=='__main__':save(Q/'metrics/plan.json',plan)
