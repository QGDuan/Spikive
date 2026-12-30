"""Independent full-file readback of all 40 released models plus 48 precursor checks.
One transient PLY at a time. No training photos or GPU required.
"""
import tempfile,time,sys,json,hashlib
import numpy as np
from pathlib import Path
from r10_pack import ROOT,STORE,base,restore,SCENES,ARMS
TMP=Path('/dev/shm/gsn10/render')
def one(sc,key,original):
    h,x=restore(sc,key);n=len(x)
    expected=base.read_csv(ROOT/f'render/{sc}/{key}_views.csv')
    sha=base.file_digest(h,x);feature=base.sha(x[:,61:93])
    base.check(all(q['ply_sha']==sha and q['feature_sha']==feature for q in expected),'evaluation archive drift')
    base.check(len(original)==n and np.array_equal(original[:,93:],x[:,93:]),'wrong point count or SNN fields')
    base.check(np.isfinite(x).all()and np.all(np.linalg.norm(x[:,57:61],axis=-1)>0),'invalid primitive')
    external=key.startswith('safe_')
    if external:
        with tempfile.TemporaryDirectory(dir=TMP)as tmp:
            path=Path(tmp)/f'{sc}.ply'
            with path.open('xb')as f:f.write(h);x.tofile(f)
            base.readback(path,h,dict(n=n,ply_sha256=sha,fields=base.hashes(h,x)))
    delta=np.linalg.norm(x[:,:3]-original[:,:3],axis=1)
    axis=np.exp(original[:,55:57].max(axis=1))
    norm=delta/axis.clip(min=1.e-12)
    quat=x[:,57:61];q0=original[:,57:61]
    dot=np.clip(np.abs((quat*q0).sum(1)/(np.linalg.norm(quat,axis=1)*np.linalg.norm(q0,axis=1))),0,1)
    angle=np.rad2deg(2*np.arccos(dot))
    sig=lambda z:1./(1.+np.exp(-np.clip(z,-80.,80.)))
    alpha=sig(x[:,54]);a0=sig(original[:,54])
    return dict(scene=sc,method=key,n=n,file_bytes=len(h)+x.nbytes,sha=sha,feature_sha=feature,readback=int(external),
        changed_xyz=int((delta>0).sum()),changed_dc=int(np.any(x[:,6:9]!=original[:,6:9],axis=1).sum()),
        changed_sh=int(np.any(x[:,9:54]!=original[:,9:54],axis=1).sum()),changed_alpha=int(np.sum(x[:,54]!=original[:,54])),
        alpha_mean=float(alpha.mean()),alpha_mean_shift=float((alpha-a0).mean()),faint_fraction=float((alpha<.01).mean()),
        newly_faint=float(((alpha<.01)&(a0>=.01)).mean()),xyz_median=float(np.median(delta)),xyz_p95=float(np.quantile(delta,.95)),
        axis_normal_median=float(np.median(norm)),axis_normal_p95=float(np.quantile(norm,.95)),rotation_deg_p95=float(np.quantile(angle,.95)))
if __name__=='__main__':
    queue=[(sc,k)for k in ['safe_rgb','warm','rgb',*sum(([q,'safe_'+q]for q in ARMS[1:]),[])]for sc in SCENES]
    TMP.mkdir(exist_ok=True,parents=True)
    done=[];previous=None;x=None
    start=time.monotonic()
    while queue:
        batch=[q for q in queue if (ROOT/f'render/{q[0]}/{q[1]}_views.csv').exists()]
        if not batch:
            if time.monotonic()-start>4200:raise RuntimeError('missing evaluations')
            time.sleep(3);continue
        for sc,k in sorted(batch):
            if sc!=previous:
                x=base.restore(sc,'rgb')[1];previous=sc
            done.append(one(sc,k,x))
            queue.remove((sc,k))
            base.write_csv(ROOT/'metrics/r10_readback.csv',done)
            print(sc,k,len(done),flush=True)
    assert len(done)==88 and sum(r['readback']for r in done)==40
