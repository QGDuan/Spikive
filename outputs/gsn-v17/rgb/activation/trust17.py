"""Optional post-fit check on disjoint training cameras, replicated for every law.
Do not open any outer image in this process. The raw training lock is never edited.
"""
from attenuation17 import *
def gradients(m,d,views):
    out=[]
    m._opacity.requires_grad_(True)
    try:
        for v in views:
            y=rgb(d,m,v)
            loss=objective(y,d.gt[v],d.window)
            out.append(torch.autograd.grad(loss,m._opacity)[0])
            del y,loss
    finally:
        m._opacity.requires_grad_(False)
    return torch.stack(out)
def trust(dz,g0,g1):
    # g0 and g1 are derivatives wrt opacity logit at the ends of the joint proposal.
    # The change in slope is a secant along the whole direction, not a Hessian diagonal.
    a=g0*dz
    b=(g1-g0)*dz
    den=(a.abs()+b.abs()).sum(0)
    w=(-a.sum(0)/den.clamp_min(1e-30)).clamp(0,1)
    assert torch.isfinite(w).all()
    return w.to(torch.float16)

def get_act(sc,t,d,m,info):
    p=A/'models'/job(sc,t);cfg=meta(p)
    blob=p.with_suffix('.zst').read_bytes()
    assert sha(blob)==cfg['sha'] and cfg['feature_sha']==info['feature_sha']
    assert cfg['r17']==info['results']['R17']['ply_sha'] and cfg['snapshot']==code()
    assert cfg['n']==len(m._xyz) and not set(cfg['fit']+cfg['val'])&set(d.held)
    return unpacklogit(blob,cfg['n']),cfg
def proposal(m,base,raw,cfg,k):
    a=BRANCHES[k];law=lawname(a)
    z=install(m,base,law,raw[:,k:k+1].contiguous())
    assert sha(z.cpu().numpy())==cfg['params'][a]['sha']
    return z
def guarded(m,a0,z,w):
    znew=a0+(z-a0)*w.float()
    m._opacity.copy_(znew)
    return znew

def learn(sc,t,d):
    st=time.monotonic();m,info=physical(sc,t)
    base=m._opacity.detach().clone()
    raw,cfg=get_act(sc,t,d,m,info)
    assert not d.held and set(d.train)==set(cfg['fit']+cfg['val'])
    assert not set(cfg['val'])&set(cfg['fit'])
    g0=gradients(m,d,cfg['val'])
    weights=[];details={}
    for k in range(len(BRANCHES)):
        z=proposal(m,base,raw,cfg,k)
        g1=gradients(m,d,cfg['val'])
        w=trust(z-base,g0,g1)
        znew=guarded(m,base,z,w)
        weights.append(w)
        details[BRANCHES[k]]=dict(mean=float(w.float().mean()),positive=float((w>0).float().mean()),
                    logit_sha=sha(znew.cpu().numpy()),abs_alpha=float((m.get_opacity-torch.sigmoid(base)).abs().mean()))
    blob=packlogit(weights)
    assert torch.equal(unpacklogit(blob,len(base)),torch.cat(weights,1))
    p=A/'trust'/job(sc,t)
    log=dict(scene=sc,teacher=t,raw_sha=cfg['sha'],check_views=cfg['val'],coefficients=details,sha=sha(blob),bytes=len(blob),
        seconds=time.monotonic()-st,code=sha((A/'trust17.py').read_bytes()),finished=stamp())
    write(p.with_suffix('.zst'),blob);write(p.with_suffix('.json'),json.dumps(log,indent=1).encode())
    print('checked',sc,t,round(log['seconds'],2),[round(details[n]['mean'],4) for n in BRANCHES],flush=True)
def rawlock():
    r=meta(A/'lock')
    assert r['r17_lock_sha']==sha((WORK/'lock.json').read_bytes()) and code()==r['code'] and entries()==r['files']
    check_lock()
    return r
def trustentries():
    return {f.name:sha(f.read_bytes())for f in sorted((A/'trust').iterdir())if f.suffix in ('.zst','.json')}
if __name__=='__main__':
    start=stamp();check_lock();driver=session()
    signature=sha((A/'trust17.py').read_bytes())
    for sc in SCENES:
        d=load_views(sc)
        for t in FIELDS:
            p=A/'models'/job(sc,t)
            for i in range(300):
                if p.with_suffix('.json').exists():break
                time.sleep(1)
            rec=A/'trust'/job(sc,t)
            if rec.with_suffix('.json').exists():
                assert meta(rec)['code']==signature;continue
            learn(sc,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    for j in range(100):
        if (A/'lock.json').exists():break
        time.sleep(1)
    rawlock();assert signature==sha((A/'trust17.py').read_bytes())
    records=trustentries();assert len(records)==64
    lock=dict(started=start,finished=stamp(),code=signature,raw_lock=sha((A/'lock.json').read_bytes()),files=records,
        protocol='Independent post-fit calibration. Raw arms remain primary for isolating activation effects. Verify all laws including logistic repeat. No test-dependent choice.')
    write(A/'trust_lock.json',json.dumps(lock,indent=1).encode());print('locked',lock['finished'])
