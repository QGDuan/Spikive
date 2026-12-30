"""Held-out replay of the exact opacity proposals. Neither calibration nor optimization."""
from trust17 import *
def checked():
    raw=rawlock();t=meta(A/'trust_lock')
    assert t['raw_lock']==sha((A/'lock.json').read_bytes()) and trustentries()==t['files']
    assert t['code']==sha((A/'trust17.py').read_bytes())
    return raw['finished'],t['finished']
def readtrust(sc,t,cfg):
    p=A/'trust'/job(sc,t);r=meta(p)
    b=p.with_suffix('.zst').read_bytes()
    assert sha(b)==r['sha'] and r['raw_sha']==cfg['sha'] and r['check_views']==cfg['val']
    return unpacklogit(b,cfg['n']),r
def replay(sc,t,d):
    st=time.monotonic();m,info=physical(sc,t)
    a0=m._opacity.detach().clone()
    raw,cfg=get_act(sc,t,d,m,info)
    wts,trustinfo=readtrust(sc,t,cfg)
    assert not d.train and set(d.held)==set(d.gt)
    names=('_xyz','_features_dc','_features_rest','_scaling','_rotation','_semantic','_snn_sh_weights','_snn_thresholds')
    checked_fixed={name:getattr(m,name).detach().clone()for name in names}
    def sample(name):return measurements(m,d,sc,t,name,d.held,'hold')
    rows=sample('R17')
    baseline=[r for r in read(WORK/f'metrics/{job(sc,t)}.csv')if r['stage']=='R17']
    assert [int(r['view'])for r in baseline]==d.held
    err=max(abs(float(b[k])-r[k])for b,r in zip(baseline,rows)for k in ('psnr','ssim','mae','edge_mae','alpha','coverage'))
    assert err<1e-4,(sc,t,err)
    for j,law in enumerate(BRANCHES):
        z=proposal(m,a0,raw,cfg,j)
        rows.extend(sample(law))
        znew=guarded(m,a0,z,wts[:,j:j+1])
        assert sha(znew.cpu().numpy())==trustinfo['coefficients'][law]['logit_sha']
        rows.extend(sample(law+'_check'))
    assert all(torch.equal(getattr(m,k),v)for k,v in checked_fixed.items())
    dump(A/f'metrics/{job(sc,t)}_outer.csv',rows)
    print('done',sc,t,len(rows),err,round(time.monotonic()-st,2),torch.cuda.max_memory_reserved()/2**20,flush=True)
if __name__=='__main__':
    part=int(sys.argv[1]);assert part in (0,1)
    q=checked();print('verified',q,stamp())
    driver=session()
    for sc in SCENES[part::2]:
        d=load_views(sc,holdout=True)
        for t in FIELDS:
            replay(sc,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    assert checked()==q
    print('finished',part,stamp())
