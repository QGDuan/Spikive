"""Train and seal all RGB deltas without loading any test photo."""
from directional import *
from pack import ARMS,pack,unpack,joint,apply_delta,digest,invariant,lock_files,stamp,write
VERSION='rgb17-centered-loo-v1'
def run(sc,t,d):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    key=job(sc,t);path=WORK/'models'/key
    m,h,x,ref=source(sc,t)
    base=joint(sc,t,h,x)
    assert digest(h,matrix(x,m))==digest(h,base)
    f=regression(m,d);w,stats=calibrate(m,d,f)
    dc,sh=appearance(f,w)
    a,st=structural_weight(m,d,f,dc,sh)
    dc0=f.dc*w[:,:1]/C0
    diff=torch.cat([dc,sh.transpose(1,2).reshape(len(x),9),dc0,a],dim=1).cpu().numpy()
    assert np.isfinite(diff).all()
    raw=diff.astype('<f2');blob=pack(raw);r=unpack(blob,len(x))
    assert np.array_equal(r.view('u2'),raw.view('u2'))
    results={}
    for arm in ARMS:
        y=apply_delta(r,base,arm)
        assert invariant(x,y) and sha(y[:,61:93])==ref['feature_sha']
        results[arm]=dict(ply_sha=digest(h,y),geometry_sha=sha(y[:,:61]),
            changed_DC=int(np.any(y[:,6:9]!=base[:,6:9],axis=1).sum()),
            changed_l1=int(np.any(y[:,9:54]!=base[:,9:54],axis=1).sum()))
    assert not m._semantic.requires_grad and m._semantic.grad is None
    assert np.array_equal(matrix(x,m),base)
    log=dict(scene=sc,teacher=t,n=len(x),method=VERSION,source=ref['ply_sha'],joint_sha=digest(h,base),
             feature_sha=ref['feature_sha'],parent_sha=ref['parent_sha'],train=d.train,**stats,**st,
             results=results,payload_sha=sha(blob),bytes=len(blob),sealed=stamp(),
             fit_code_sha=sha((WORK/'directional.py').read_bytes()),float16_round_max=float(abs(raw.astype('f4')-diff).max()),
             seconds=round(time.monotonic()-start,3),gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write(path.with_suffix('.zst'),blob)
    write(path.with_suffix('.json'),json.dumps(log,indent=1).encode())
    print('sealed',key,log['seconds'],len(blob),log['mean_leverage'],log['avg'],log['weight'],results['R17']['changed_l1'],flush=True)
if __name__=='__main__':
    assert not (WORK/'lock.json').exists()
    code_sha=sha((WORK/'directional.py').read_bytes());begin=stamp()
    driver=session()
    for sc in SCENES:
        d=load_views(sc)
        for t in FIELDS:
            p=WORK/'models'/job(sc,t)
            if p.with_suffix('.json').exists():
                assert meta(p)['fit_code_sha']==code_sha and meta(p)['train']==d.train
                continue
            run(sc,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    assert code_sha==sha((WORK/'directional.py').read_bytes())
    audit=dict(start=begin,sealed=stamp(),main='R17',arms=ARMS,base='Joint16',method=VERSION,
        protocol='Fixed roster of 8 scenes x 4 models; camera means, then equal weights across models and scenes. 43 unchanged held views. No per-scene method choice.',
        files=lock_files())
    write(WORK/'lock.json',json.dumps(audit,indent=1).encode())
    print('lock',audit['sealed'])
