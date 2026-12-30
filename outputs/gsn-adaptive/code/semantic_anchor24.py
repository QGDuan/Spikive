"""One additional 5k-step retention experiment on scan24, separate from both arms.

The 15 real training cameras determine all FHGS and density terms. 32 additional
poses supply only RGB and accumulated-alpha targets from the frozen old PLY.
The two evaluation cameras are excluded from all objectives and targets.
"""
import csv
import hashlib
import json
import random
import time
import sys

import torch
from train_extended import W, RUN, OUT, config, make_trainer, digest
from resume24 import prepare, resume, TRAIN, EVAL, MODEL, ROOT
from semantic_density import install

STEP=35000
ARM='anchored'
DEST=W/ARM/'scan24'
SPEC=dict(stride=4,resolution_factor=2,rgb=2.,alpha=1.25,seed=3024,
          density_threshold=.0004,density_until_exclusive=34001,opacity_cull=.0005,
          lr_multipliers=dict(position_lr_init=.08,position_lr_final=.08,feature_lr=.1,
                              scaling_lr=.06,rotation_lr=.08,opacity_lr=.04))

@torch.no_grad()
def references(tr):
    from core.camera import Camera
    from core.renderer import render
    scale=SPEC['resolution_factor']
    pool={}
    bg=torch.zeros(3,device='cuda')
    for c in tr.cameras.all_cameras('train'):
        t=int(c.image_name)
        if t in EVAL or t in TRAIN:continue
        # Preserve the original field of view, aspect and camera transform.
        w,h=c.image_width//scale,c.image_height//scale
        assert w>400 and h>300,(t,w,h)
        cam=Camera(c.colmap_id,c.R,c.T,c.FoVx,c.FoVy,image_name=c.image_name,
                   width=w,height=h,semantic=torch.zeros((32,h,w),dtype=torch.float32))
        assert torch.equal(cam.full_proj_transform,c.full_proj_transform)
        pkg=render(cam,tr.gaussians,tr.pipe,bg)
        ref=torch.cat([pkg['render'],pkg['rend_alpha']],0).detach().cpu().contiguous()
        assert torch.isfinite(ref).all()
        cam.release_gpu_cache()
        del pkg
        pool[t]=(cam,ref)
    assert len(pool)==32 and set(pool).isdisjoint(TRAIN+EVAL)
    h=hashlib.sha256()
    for t in sorted(pool):h.update(pool[t][1].numpy().tobytes())
    return pool,h.hexdigest()


def run():
    if (DEST/'success.json').exists():return
    start=time.perf_counter()
    DEST.mkdir(exist_ok=True,parents=True)
    c=config(RUN/'scenes/scan24/config.json')
    c['project']=RUN/'corrected';c['gsn']['examples']=[]
    prepare(c)
    model=DEST/f'gs_model/gs_{STEP}.ply'
    c['model']=str(model)
    (DEST/'config.json').write_text(json.dumps(c,indent=2,default=str))
    initial=c['workspace']/'points3d_with_features.ply'
    tr=make_trainer(c,DEST,STEP,prepared=True)
    from core.renderer import render
    import non_diff_mechanism
    assert str(c['project']) in non_diff_mechanism._C.__file__
    resume(tr,c)
    assert not tr.gaussians.get_semantic.requires_grad
    tr.save_iterations=[STEP];tr.test_iterations=[]
    opt=tr.cfg['optimization']
    for k,mul in SPEC['lr_multipliers'].items():opt[k]*=mul
    changes=dict(densify_until_iter=SPEC['density_until_exclusive'],
                 densify_grad_threshold=SPEC['density_threshold'],opacity_cull=SPEC['opacity_cull'])
    opt.update(changes)
    for k,v in changes.items():setattr(tr.densification,k,v);setattr(tr,k,v)
    tr.memory_policy.release_camera_cache_after_iter=True
    tr.cfg['training']['memory']['release_camera_cache_after_iter']=True
    pool,reference_hash=references(tr)
    rng=random.Random(SPEC['seed'])
    ids=sorted(pool)
    plan=[]
    while len(plan)<5000//SPEC['stride']:
        epoch=ids[:];rng.shuffle(epoch);plan+=epoch
    plan=plan[:5000//SPEC['stride']]
    print('Teacher poses',ids,'from frozen 30k PLY. Reference SHA',reference_hash,flush=True)
    meta=dict(init_sha256=digest(initial),cfg=tr.cfg,checkpoints=[STEP],scene='scan24',version=ARM,
              start=30000,freeze_growth_at=480000,extension=non_diff_mechanism._C.__file__,
              anchor_spec=SPEC,anchor_views=ids,anchor_sha256=reference_hash,
              anchor_plan_sha256=hashlib.sha256(bytes(plan)).hexdigest())
    (DEST/'training.json').write_text(json.dumps(meta,indent=2,default=str))
    base=tr.loss_computer
    log=(OUT/'metrics/train_anchored_scan24.csv').open('w',encoding='utf-8-sig')
    wr=csv.writer(log)
    wr.writerow(['scene','arm','step','view','gs','alpha','rgb','feat_gt','feat_cf','normal','total',
                 'elapsed','paused_growth','anchor_view','anchor_rgb','anchor_alpha'])
    aux=(OUT/'metrics/semantic_anchor24.csv').open('w',encoding='utf-8-sig')
    ar=csv.writer(aux)
    ar.writerow(['iteration','view','rgb_l1','alpha_l1'])
    cutoff=tr.densification.densify_grad_threshold
    views=hashlib.sha256()
    calls=[]
    def trace(pkg,cam,it):
        assert int(cam.image_name) in TRAIN
        loss=base(pkg,cam,it)
        views.update((str(cam.image_name)+'\n').encode())
        n=tr.gaussians.num_points
        tr.densification.densify_grad_threshold=1.e12 if n>=480000 else cutoff
        entry=['','','']
        if it%SPEC['stride']==0:
            t=plan[len(calls)]
            assert t not in EVAL and t not in TRAIN
            pose,target=pool[t]
            out=render(pose,tr.gaussians,tr.pipe,tr.background)
            ref=target.to(device='cuda')
            rgb=(out['render']-ref[:3]).abs().mean()
            alpha=(out['rend_alpha']-ref[3:]).abs().mean()
            loss['total']=loss['total']+SPEC['rgb']*rgb+SPEC['alpha']*alpha
            pose.release_gpu_cache()
            calls.append(t)
            entry=[t,float(rgb.detach()),float(alpha.detach())]
            ar.writerow([it,*entry])
        if it==30001 or it%100==0:
            if tr.gaussians.get_semantic.requires_grad:raise ValueError('unfrozen feature')
            if not torch.isfinite(loss['total']):raise FloatingPointError('training loss')
            wr.writerow(['scan24',ARM,it,cam.image_name,n,float(pkg['rend_alpha'].detach().mean()),
                        *[float(loss[k].detach()) for k in ['rgb','feature_gt','feature_cf','normal','total']],
                        time.perf_counter()-start,int(n>=480000),*entry])
            log.flush();aux.flush()
        return loss
    tr.loss_computer=trace
    ctl=install(tr,log_path=OUT/'metrics/density_anchored_scan24.csv')
    try:tr.run()
    finally:tr.cleanup();log.close();aux.close()
    assert calls==plan and len(calls)==1250
    assert meta['init_sha256']==digest(initial) and model.is_file()
    shared=json.loads((W/'control/scan24/success.json').read_text())
    assert shared['init_sha256']==meta['init_sha256'] and shared['view_digest']==views.hexdigest()
    assert not tr.gaussians.get_semantic.requires_grad
    meta.update(n=tr.gaussians.num_points,view_digest=views.hexdigest(),sec=time.perf_counter()-start,
                model_sha256=digest(model),guidance=ctl.summary(),auxiliary_calls=len(calls),
                peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
    tmp=DEST/'success.tmp';tmp.write_text(json.dumps(meta,indent=2,default=str))
    tmp.replace(DEST/'success.json')
    print('scan24',ARM,meta['n'],meta['sec'],flush=True)

if __name__=='__main__':run()
