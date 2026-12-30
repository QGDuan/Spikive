"""Train optical split compensation, fix the primary arm and seal all deltas before opening held cameras."""
from gradient18 import *
from pack18 import *
VERSION='rgb18-family-H1-ridge-half-18'
N=18

def run(sc,t,d,trace,mat,fit):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    key=job(sc,t);path=BASE/'models'/key
    m,h,x,ref,y0=field(sc,t)
    assert not d.held and set(d.train)==set(d.cam)
    parent=np.load(R.parent/f'ply/{sc}/{t}.parent.npy')
    assert sha(parent)==ref['parent_sha']
    p=collect(sc,t,m,d,d.train,trace,mat)
    assert all(not g.requires_grad for g in (p.diag,p.b,p.lam))
    plain,cr=cg(p,mat,steps=(N,))
    edge,ce=solve(p,mat,steps=(N,),edge=True,reduce=False)
    assert ARMS==('S18','P18','R18')
    steps=(plain[N]*.5,edge[N],edge[N]*.5)
    proposals=[]
    for step in steps:
        dc=m._features_dc[:,0].clone()
        dc[p.rows]+=step/C0
        proposals.append(dc.cpu().contiguous().numpy())
    blob=pack(proposals,y0)
    a=unpack(blob,len(x));results={}
    for arm,proposal,step in zip(ARMS,proposals,steps):
        y=apply_delta(a,y0,arm)
        assert np.array_equal(proposal.view('u4'),y[:,6:9].view('u4'))
        assert only_dc(y0,y) and invariant(x,y) and sha(y[:,61:93])==ref['feature_sha']
        results[arm]=dict(ply_sha=digest(h,y),geometry_sha=sha(y[:,:61]),
            changed_DC=int(np.any(y[:,6:9]!=y0[:,6:9],axis=1).sum()),changed_l1=0,
            rms=float(step.square().mean().sqrt()),max_abs=float(step.abs().max()))
    assert not m._semantic.requires_grad and m._semantic.grad is None
    assert digest(h,matrix(x,m))==digest(h,y0)
    log=dict(scene=sc,teacher=t,n=len(x),method=VERSION,source=ref['ply_sha'],base_sha=digest(h,y0),
             feature_sha=ref['feature_sha'],parent_sha=ref['parent_sha'],train=d.train,
             results=results,payload_sha=sha(blob),bytes=len(blob),sealed=stamp(),n_touched=p.M,
             checks=p.info,iterations=N,rgb_residual=cr,h1_residual=ce,fit_code_sha=fit,
             seconds=round(time.monotonic()-start,3),gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write(path.with_suffix('.zst'),blob)
    write(path.with_suffix('.json'),json.dumps(log,indent=1).encode())
    print('sealed',key,log['seconds'],len(blob),results['R18']['changed_DC'],log['checks'],log['gpu_reserved_mib'],flush=True)

def signature():
    files=[BASE/k for k in ('field18.py','family.py','optical_kernel.py','inverse18.py','gradient18.py','pack18.py','train18.py','env.sh','eval18.py','export18.py')]
    return sha(b''.join(x.read_bytes() for x in files))
if __name__=='__main__':
    assert not (BASE/'lock.json').exists()
    old.check_lock()
    code_sha=signature();begin=stamp()
    driver=session();trace,mat=optical_kernel.load()
    print('precommit',begin,VERSION,code_sha,flush=True)
    for sc in SCENES:
        d=load_views(sc)
        for t in FIELDS:
            p=BASE/'models'/job(sc,t)
            if p.with_suffix('.json').exists():
                assert meta(p)['fit_code_sha']==code_sha and meta(p)['train']==d.train and meta(p)['payload_sha']==sha(p.with_suffix('.zst').read_bytes())
                continue
            run(sc,t,d,trace,mat,code_sha);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    assert signature()==code_sha
    audit=dict(start=begin,sealed=stamp(),main='R18',arms=ARMS,base='R17',method=VERSION,
        protocol='Training-only pilot. Unchanged 43 test views. Macro mean over cameras then teachers then scenes. S18 no derivatives, P18 no midpoint, R18 H1 midpoint. 18 PCG steps throughout. No field-specific selection.',
        files=lock_files(),base_lock=sha((OLD/'lock.json').read_bytes()),build=json.loads((optical_kernel.RUN/'build.json').read_text()))
    write(BASE/'lock.json',json.dumps(audit,indent=1).encode())
    print('lock',audit['sealed'])
