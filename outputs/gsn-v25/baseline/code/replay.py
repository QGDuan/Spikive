"""CPU confirmation of the locked F24 kernel and actual spike accessibility. No segmentation references."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import hashlib, json, os, csv, subprocess, tempfile, argparse, gzip
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D=Path(__file__).resolve().parents[1]; X=D.parent; O=X.parent
A=X/'ref24'/'assets'; V=Path(os.environ.get('ARCHIVED_V24',(_sp_data + '/gsn-v24')))
P=O/'gsn-v14/ply'
T=['dinov3','radio','sam1','sam2']
S=['horse','truck','garden','room','lounge','bonsai','scan24','scan97']
def read(p):return json.loads(Path(p).read_text())
def sha(v):return hashlib.sha256(v if isinstance(v,bytes) else np.ascontiguousarray(v)).hexdigest()
def store(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(path,rows):
    with path.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def verify():
    checks={}
    for name in ('plan','ids'):
        record=read(V/'metrics'/(name+'.json'))
        for k,s in record['sha'].items():
            assert sha((V/k).read_bytes())==s,k
            if k.startswith(('code/','models/','protocol/','cameras/')):
                copy=(X/'ref24' if k.startswith('code/') else A)/k
                assert sha(copy.read_bytes())==s,k
        checks[name]=len(record['sha'])
    return checks
def layout(native):
    return ((D/'pairs-native',D/'metrics/native') if native else (D/'pairs',D/'metrics'))
def network(base,s,t,n,f,xyz,own):
    tag=s+'_'+t
    adj=np.fromfile(base/'adj'/(t if own else '')/f'{s}.adj','<u4').reshape(n,12)
    info=read(base/'links'/f'{tag}.json')
    gate=read(base/'time12'/f'{tag}.json');end=read(base/'end14'/f'{tag}.json')
    assert sha(f)==info['feature']==gate['feature_sha']==end['feature']
    assert sha(xyz)==info['xyz']==gate['xyz_sha']
    assert sha(adj)==info['adj']==gate['adj_sha']==end['adj']
    assert all((a['scene'],a['teacher'])==(s,t) for a in (info,gate,end))
    if own:
        with (D/'metrics/geometry-sha.csv').open() as h:
            a=next(row for row in csv.DictReader(h) if row['scene']==s and row['teacher']==t)
        assert info['adj']==a['new_12nn'] and info['xyz']==a['xyz']
    with np.load(base/'links'/f'{tag}.npz',allow_pickle=False) as z:
        c=z['codes'];W=z['F24']
    assert sha(c)==info['codes'] and sha(W)==info['F24']
    assert not W[0].any() and not W[:,0].any()
    return adj,info,gate,end,c,W
def job(args):
    s,t,arm,limit,native=args;tag=s+'_'+t
    pairs,metrics=layout(native)
    lock=arm in ('F24','Unrepaired')
    own=arm in ('Own25','F25','Unrepaired')
    assert arm!='Unrepaired' or native
    assert not native or own
    old=A/'models';meta=read(P/s/(t+'.json'));n=meta['n']
    x=np.memmap(P/s/(t+'.ply'),dtype='<f4',mode='r',offset=meta['header'],shape=(n,110))
    f=x[:,61:93].copy();xyz=x[:,:3].copy()
    net=X/'models/native'
    adj,info,gate,end,code0,W0=network(net if native else old,s,t,n,f,xyz,native)
    b,u,p,g,rho=gate['w'];ceiling=b-u*.5+p+g
    assert min(u,p,g,rho)>=0 and rho<=1 and ceiling<0
    valid=np.einsum('ij,ij->i',f,f)>.5
    assert not np.any(code0[~valid])
    missing=valid&(code0==0);active=code0>0
    while True:
        ids=np.flatnonzero(missing&~active)
        live=ids[active[adj[ids]].any(1)]
        if not len(live):break
        active[live]=True
    cohort=missing.astype('u1')+(missing&~active).astype('u1')
    core=X/'ref24/code/core.cjs'
    if own and not native:
        adj,info,gate,end,code0,W0=network(net,s,t,n,f,xyz,True)
    if lock:
        code,W=code0,W0
    else:
        folder=X/'models'/('own' if own else 'links')
        metadata=read(folder/f'{tag}.json')
        assert all(metadata[k]==info[k] for k in ('scene','teacher','feature','xyz','adj'))
        with np.load(folder/f'{tag}.npz',allow_pickle=False) as z:
            code_key='Addr25' if arm=='Addr25' else 'codes'
            code=z[code_key];W=W0 if arm in ('Harm25','Addr25') else z['F25']
        assert sha(code)==metadata[code_key]
        assert sha(W)==(info['F24'] if arm in ('Harm25','Addr25') else metadata['F25'])
        assert np.array_equal(code>0,valid) and np.array_equal(code[code0>0],code0[code0>0])
    assert code.dtype==np.uint16 and W.dtype==np.uint8
    case=read(V/'predictions/F24'/f'{tag}.json')
    with np.load(V/'predictions/F24'/f'{tag}.npz',allow_pickle=False) as z:
        a,off=z['ids'],z['offset']
        assert len(case)+1==len(off) and off[0]==0 and off[-1]==len(a)
        for q,lo,hi in zip(case,off,off[1:]):
            assert sha(a[lo:hi])==q['ids'] and (q['seed']==a[lo] if lo<hi else q['seed']==-1)
    input_sets=[dict(set='archive',queries=case,expect=arm=='F24')]
    learned=read(X/('models/calib' if arm=='Bound25' else 'models/receiver')/f'{tag}.json') if arm in ('F25','Bound25') else gate
    assert (learned['scene'],learned['teacher'])==(s,t)
    if arm in ('F25','Bound25'):
        assert learned['feature']==sha(f) and learned['codes']==sha(code) and learned['W']==sha(W)
        assert np.allclose(learned['w0'],gate['w'],rtol=0.,atol=1e-8)
    cfg=dict(n=n,tag=tag,arm=arm,limit=limit,w=learned['w'],terminal=end['sphere'],core=str(core),
        core_sha=sha(core.read_bytes()),cases=input_sets,lock_pairs=lock)
    locked=pairs/(tag+'.json')
    if not lock:
        assert sha(locked.read_bytes())==read(pairs/'manifest.json')[tag]
        cfg['pairs']=read(locked)
    arrays=dict(x=xyz,f=f,codes=code,W=W,adj=adj,cohort=cohort)
    with tempfile.TemporaryDirectory(dir=D/'work') as tmp:
        tmp=Path(tmp);cfg['sha']={k:sha(v) for k,v in arrays.items()}
        for k,a in arrays.items():a.tofile(tmp/k)
        store(tmp/'job.json',cfg)
        subprocess.run(['node',str(D/'code/replay.cjs'),str(tmp)],check=True,cwd=D)
        rec=read(tmp/'out.json')
    rows=rec.pop('locked')
    if locked.exists():
        assert read(locked)==rows
    else:
        assert lock;store(locked,rows)
    rec['locked_sha']=sha(locked.read_bytes())
    rec['min_support']=(u-b-p-g)/(2*u)
    rec['w']=cfg['w'];rec['gate_sha']=sha(json.dumps(cfg['w']).encode())
    rec['ceiling']=ceiling;rec['sha']=cfg['sha'];rec['core_sha']=cfg['core_sha']
    folder=metrics/arm;folder.mkdir(parents=True,exist_ok=True)
    with gzip.open(folder/(tag+'.json.gz'),'wt',encoding='utf-8') as h:json.dump(rec,h,separators=(',',':'))
    print(tag,'U0',int((cohort==2).sum()),'old clicks',len(case),'done',flush=True)
def collect(arm,scenes,native):
    _,metrics=layout(native);folder=metrics/arm
    structural=[];trials=[];clicks=[]
    for s in scenes:
        for t in T:
            with gzip.open(folder/(s+'_'+t+'.json.gz'),'rt',encoding='utf-8') as h:r=json.load(h)
            for a in r['structural']:structural.append(dict(scene=s,teacher=t,ceiling=r['ceiling'],**a))
            for a in r['trials']:
                trials.append(dict(scene=s,teacher=t,**{k:v for k,v in a.items() if k!='rows'}))
            for a in r['results']:
                focus=a['groupSummary'][1];rows=a['rows']
                clicks.append(dict(scene=s,teacher=t,cohort=a['set'],n=len(rows),touch_queries=sum(int(row['focus']>0) for row in rows),
                   **{k:sum(row[k] for row in rows) for k in ('focus','stop','fired','wait','terminal')},
                   **{k:v for k,v in focus.items() if k!='group'}))
    table(folder/'structural.csv',structural);table(folder/'interventions.csv',trials);table(folder/'clicks.csv',clicks)
    def summary(rows):
        return {k:(max if k=='max' else sum)(r[k] for r in rows) for k,v in rows[0].items() if type(v) is int}
    total={}
    for k,rows in [('structural',structural),('interventions',trials)]:
        total[k]={g:summary([r for r in rows if r['group']==g]) for g in ('stranded','last_mile')}
    total['clicks']=summary(clicks)
    total['zero_code_max_range']=[min(r['ceiling'] for r in structural),max(r['ceiling']for r in structural)]
    store(folder/'summary.json',total);print(total,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arm',default='F24',choices=['F24','Addr25','Harm25','Scale25','Bound25','F25','Own25','Unrepaired']);ap.add_argument('--scene',nargs='+',choices=S,default=S)
    ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--native-cohort',action='store_true')
    arg=ap.parse_args();pairs,metrics=layout(arg.native_cohort)
    if arg.arm=='F24':store(D/'metrics/locked.json',verify())
    with ProcessPoolExecutor(max_workers=arg.jobs) as pool:
        list(pool.map(job,[(s,t,arg.arm,arg.limit,arg.native_cohort) for s in arg.scene for t in T]))
    if arg.arm in ('F24','Unrepaired') and len(arg.scene)==len(S):
        store(pairs/'manifest.json',{s+'_'+t:sha((pairs/(s+'_'+t+'.json')).read_bytes()) for s in S for t in T})
    collect(arg.arm,arg.scene,arg.native_cohort)
