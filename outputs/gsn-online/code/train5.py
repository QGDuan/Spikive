"""Train frozen-feature FHGS in separate workspaces. The two arms share the same training schedule."""
import csv, json, hashlib, sys, time
from pathlib import Path
import numpy as np
import torch
from more_train import make_trainer
from dtu_scene import config
OUT=Path(__file__).resolve().parents[1]
RUN=OUT.parents[1]/'work/interactive'
import os
W=Path(os.environ['GSN5_TMP'])
STEPS={'room':8500,'scan97':10000,'scan24':35000,'truck':5500,'bonsai':5500,'garden':5500,'horse':5500,'lounge':5500}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(sc,version):
    assert version in ['v5','paired','key','input','geo','mass','clean','uniform','relief','retain']
    tag='' if version=='v5' else version+'_'
    step=5500 if version in ("uniform","relief","retain") else STEPS[sc]
    dest=W/version/sc
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'success.json').exists():return
    c=config(RUN/'scenes'/sc/'config.json')
    c['project']=RUN/'corrected';c['gsn']['examples']=[]
    if version=='clean':c['workspace']=OUT/'prepared'/sc
    if sc=='scan97':c.update(workspace=RUN/'rbf/long/recovered/scan97',input_path=RUN/'rbf/long/recovered/scan97/images')
    if sc=='scan24':
        from resume24 import prepare
        prepare(c)
    model=dest/f'gs_model/gs_{step}.ply'
    c['model']=str(model)
    (dest/'config.json').write_text(json.dumps(c,indent=2,default=str))
    initial=c['workspace']/'points3d_with_features.ply'
    start=time.perf_counter()
    tr=make_trainer(c,dest,step,prepared=True)
    import non_diff_mechanism
    assert str(c['project']) in non_diff_mechanism._C.__file__
    if sc=='scan24' and version not in ('uniform','relief','retain'):
        from resume24 import resume
        resume(tr,c)
    if version=='clean':
        raw=tr.gaussians.get_semantic.detach().cpu().numpy()
        assert hashlib.sha256(raw.tobytes()).hexdigest()==json.loads((c['workspace']/'manifest.json').read_text())['feature_sha256']
    assert not tr.gaussians.get_semantic.requires_grad
    tr.save_iterations=[step];tr.test_iterations=[]
    # Identical immutable input tensors may remain on the GPU between visits.
    # This option only changes their lifetime. Keep training timings separate.
    import os
    if os.environ.get('GSN_RETAIN_FEATURES','1')=='1':
        tr.memory_policy.release_camera_cache_after_iter=False
        tr.cfg['training']['memory']['release_camera_cache_after_iter']=False
    meta=dict(init_sha256=digest(initial),cfg=tr.cfg,checkpoints=[step],scene=sc,version=version,start=30000 if sc=='scan24' and version not in ('uniform','relief','retain') else 0,freeze_growth_at=480000,extension=non_diff_mechanism._C.__file__)
    (dest/'training.json').write_text(json.dumps(meta,indent=2,default=str))
    support=None
    if version in ('key','geo','input','mass','clean'):
        from input5 import install as sampler
        sampler(tr,sc,mode='keyframes')
        from support5 import Support
        support=Support(tr,sc,version)
    if version=='relief':
        from support5 import Support
        support=Support(tr,sc,'mass')
        support.dest=OUT/f'metrics/support_relief_{sc}.csv'
    base=tr.loss_computer
    log=(OUT/'metrics'/f'train_{version}_{sc}.csv').open('w',encoding='utf-8-sig')
    wr=csv.writer(log);wr.writerow(['scene','arm','step','view','gs','alpha','rgb','feat_gt','feat_cf','normal','total','elapsed','paused_growth'])
    cutoff=tr.densification.densify_grad_threshold
    views=hashlib.sha256()
    def trace(pkg,cam,it):
        loss=base(pkg,cam,it)
        views.update((str(cam.image_name)+'\n').encode())
        n=tr.gaussians.num_points
        tr.densification.densify_grad_threshold=1.e12 if n>=480000 else cutoff
        if it==1 or it%100==0:
            if tr.gaussians.get_semantic.requires_grad:raise ValueError('unfrozen feature')
            if not torch.isfinite(loss['total']):raise FloatingPointError('training loss')
            wr.writerow([sc,version,it,cam.image_name,n,float(pkg['rend_alpha'].detach().mean()),
                       *[float(loss[k].detach()) for k in ['rgb','feature_gt','feature_cf','normal','total']],time.perf_counter()-start,int(n>=480000)])
            log.flush()
        return loss
    tr.loss_computer=trace
    from online import Online
    online=Online(tr,sc,meta['start'],tag=tag,threads=4 if version=='clean' else 1)
    if version!='paired':
        from uncertainty_density import install
    else:
        from semantic_density import install
    ctl=install(tr,log_path=OUT/'metrics'/f'density_{tag}{sc}.csv')
    if version=='retain':
        from prune5 import opacity_only
        opacity_only(tr.gaussians)
        meta['size_pruning']=False
    try:tr.run()
    finally:tr.cleanup();log.close()
    meta['online']=online.save(OUT/'models'/f'{tag}{sc}.bin')
    if support is not None:meta.update(support=support.summary(),sampling=tr.camera_sampler.summary() if hasattr(tr.camera_sampler,'summary') else 'unchanged')
    assert meta['init_sha256']==digest(initial) and model.is_file()
    meta.update(n=tr.gaussians.num_points,view_digest=views.hexdigest(),sec=time.perf_counter()-start,model_sha256=digest(model),guidance=ctl.summary() if ctl else None)
    (dest/'success.json').write_text(json.dumps(meta,indent=2,default=str))
    print(sc,version,meta['n'],meta['sec'],flush=True)
if __name__=='__main__':
    import fcntl
    scene,arm=sys.argv[1:]
    lock=W/arm/scene/'.lock'
    lock.parent.mkdir(exist_ok=True,parents=True)
    with lock.open('w') as guard:
        fcntl.flock(guard.fileno(),fcntl.LOCK_EX)
        run(scene,arm)
