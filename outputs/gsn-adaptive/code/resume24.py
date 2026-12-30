"""Warm-start from archived DTU scan24 splats, not a fresh reconstruction.

Only the 15 available training-view photos are sent to the frozen teacher.
The 49 original camera poses and two available evaluation images stay accessible
to the renderer. No test semantic, target, mask, click or score is loaded.
"""
import csv
import fcntl
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

OUT=Path(__file__).resolve().parents[1]
BASE=OUT.parents[1]
RUN=BASE/'work/interactive'
SOURCE=BASE/'work/stop/perf_scene'
MODEL=SOURCE/'gs_model/gs_30000.ply'
ROOT=RUN/'adaptive/resume24'
TRAIN=json.loads((OUT.parent/'gsn-lab/tokens/manifest.json').read_text())['scan24']['views']
EVAL=[23,43]
START=30000
assert len(TRAIN)==len(set(TRAIN))==15 and set(TRAIN).isdisjoint(EVAL)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
    return h.hexdigest()

def link(target,source):
    if not target.exists():target.symlink_to(source.resolve(strict=True))
    assert target.resolve(strict=True)==source.resolve(strict=True)

def pointcloud(path):
    """Initialization adapter only. All parameters are restored exactly in resume()."""
    v=PlyData.read(MODEL)['vertex'].data
    attributes=['x','y','z','nx','ny','nz']+[f'semantic_{i}' for i in range(32)]
    d=np.empty(len(v),dtype=[(k,'<f4') for k in attributes]+[(k,'u1') for k in ('red','green','blue')])
    for k in attributes:d[k]=v[k]
    for i,k in enumerate(['red','green','blue']):
        d[k]=np.rint((.5+.28209479177387814*v['f_dc_'+str(i)])*255).clip(0,255)
    tmp=path.with_suffix('.tmp')
    PlyData([PlyElement.describe(d,'vertex')],text=False,byte_order='<').write(str(tmp))
    tmp.replace(path)

def generate(project):
    sys.path[:0]=[str(project),str(project/'libs')]
    from libs.colmap.colmap import read_cameras_binary,read_images_binary
    from core.feature import FeatureExtractor
    from utils import Config
    ims=read_images_binary(ROOT/'images.bin')
    cs=read_cameras_binary(ROOT/'cameras.bin')
    sizes={int(Path(i.name).stem):(cs[i.camera_id].width,cs[i.camera_id].height) for i in ims.values()}
    assert len(ims)==len(sizes)==49 and len(cs)==49
    for i in TRAIN+EVAL:
        name=f'{i:04d}.png'
        source=RUN/'reference'/name
        with Image.open(source) as im:assert im.size==sizes[i],(name,im.size,sizes[i])
        link(ROOT/'images_undistorted'/name,source)
        if i in TRAIN:link(ROOT/'images'/name,source)
    assert sorted(int(x.stem) for x in (ROOT/'images').glob('*.png'))==sorted(TRAIN)
    cfg=Config()
    cfg._data['workspace']['root']=str(ROOT)
    cfg._data['output']['save_visualization']=False
    extractor=FeatureExtractor.from_config(cfg,input_path=str(ROOT/'images'))
    try:
        with torch.inference_mode():extractor.run()
    finally:
        extractor.unload()
    # Check teacher parity only at training samples. Never use held-out clicks.
    matches=[]
    for i in TRAIN:
        name=f'{i:04d}.pt'
        f=torch.load(ROOT/'semantics'/name,map_location='cpu',weights_only=True)
        w,h=sizes[i]
        assert tuple(f.shape)==(32,h,w) and torch.isfinite(f).all()
        with np.load(BASE/f'work/stop/obs/fr{i}.npz') as a:
            mask=a['peak']>0
            z=torch.nn.functional.normalize(f[:,a['y'],a['x']].T.contiguous(),dim=1).half().numpy()
            delta=np.abs(z[mask].astype('f4')-a['f'][mask].astype('f4'))
            matches.append(dict(view=i,width=w,height=h,points=int(mask.sum()),max_abs=float(delta.max(initial=0)),
                                mean_abs=float(delta.mean()),exact_fraction=float((delta.max(axis=1)==0).mean())))
    return matches

def prepare(c):
    ROOT.mkdir(parents=True,exist_ok=True)
    c.update(workspace=ROOT,input_path=ROOT/'images')
    with (ROOT/'prepare.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        model_sha=digest(MODEL)
        ready=ROOT/'ready.json'
        for p in ('images','images_undistorted','semantics'):(ROOT/p).mkdir(exist_ok=True)
        for p in ('cameras.bin','images.bin'):link(ROOT/p,SOURCE/p)
        seed=ROOT/'points3d_with_features.ply'
        if not ready.exists():
            pointcloud(seed)
            check=generate(c['project'])
            meta=dict(source_sha256=model_sha,initial_sha256=digest(seed),n=219784,
                      train=TRAIN,pair=EVAL,registered=49,teacher='sam_vit_h_4b8939',parity=check)
            (OUT/'metrics/semantic_scan24_teacher.json').write_text(json.dumps(meta,indent=2))
            ready.write_text(json.dumps(meta,indent=2))
        else:
            meta=json.loads(ready.read_text())
            assert meta['source_sha256']==model_sha and meta['initial_sha256']==digest(seed)
            assert meta['train']==TRAIN
        assert sorted(int(x.stem) for x in (ROOT/'semantics').glob('*.pt'))==sorted(TRAIN)
        return meta

@torch.no_grad()
def resume(tr,c):
    """Restore all PLY channels bit for bit. Adam moments are unavailable."""
    if c['workspace']!=ROOT or tr.iterations<=START:raise ValueError('invalid warm start')
    if hasattr(tr,'resume24'):raise ValueError('duplicate warm start')
    meta=json.loads((ROOT/'ready.json').read_text())
    assert digest(MODEL)==meta['source_sha256']
    g=tr.gaussians
    assert g.max_sh_degree==3 and g.num_points==meta['n'] and not g.get_semantic.requires_grad
    camera_registry=tr.cameras.all_cameras('train')
    assert len(camera_registry)==49
    cameras=tr.cameras.ready_cameras('train')
    assert sorted(int(cam.image_name) for cam in cameras)==sorted(TRAIN)
    for cam in cameras:
        assert tuple(cam.original_image.shape)==(3,cam.image_height,cam.image_width)
        assert tuple(cam._semantic_cpu.shape)==(32,cam.image_height,cam.image_width)
    a=PlyData.read(MODEL)['vertex'].data
    def fields(prefix,n):
        return torch.as_tensor(np.stack([a[prefix+str(i)] for i in range(n)],axis=1),device=g.device)
    g._features_dc.copy_(fields('f_dc_',3)[:,None,:])
    g._features_rest.copy_(fields('f_rest_',45).reshape(-1,3,15).transpose(1,2))
    g._opacity.copy_(torch.as_tensor(np.array(a['opacity'])[:,None],device=g.device))
    g._scaling.copy_(fields('scale_',2))
    g._rotation.copy_(fields('rot_',4))
    g._snn_sh_weights.copy_(fields('snn_sh_weight_',16))
    g._snn_thresholds.copy_(torch.as_tensor(np.array(a['snn_threshold'])[:,None],device=g.device))
    g.active_sh_degree=g.max_sh_degree
    # Serialization has a known 110-channel order. Verify every attribute,
    # including frozen semantics and coordinates, against the original PLY.
    names=g.construct_list_of_attributes()
    assert names==list(a.dtype.names)
    j=0
    for block in g._prepare_ply_data():
        for column in block.T:
            if not np.array_equal(column,a[names[j]]):
                raise ValueError('checkpoint mismatch: '+names[j])
            j+=1
    assert j==len(names)
    # Continue the spatial LR and normal schedules at the actual time index.
    # Both arms re-open densification, disable opacity resets and use a
    # conservative opacity floor for the converged 30k model.
    schedule=dict(densify_from_iter=START,densify_until_iter=tr.iterations,
                  opacity_reset_interval=10**9,opacity_cull=.005)
    for key,val in schedule.items():
        setattr(tr.densification,key,val);setattr(tr,key,val)
    tr.cfg['optimization'].update(schedule)
    tr.cfg['warm_start']=dict(step=START,source_sha256=meta['source_sha256'],adam_moments='reset',
                              channels_equal=j,original_camera_count=49,train=TRAIN,eval=EVAL)
    tr.resume24=True
    old_loop=tr._train_loop
    def warm(first_iter):
        if first_iter!=0:raise ValueError('a second offset must not be applied')
        return old_loop(START)
    tr._train_loop=warm
    print('scan24 warm start',len(a),'points',j,'equal channels',len(cameras),'training views',flush=True)

def smoke():
    from dtu_scene import config
    from more_train import make_trainer
    from semantic_density import install
    c=config(RUN/'scenes/scan24/config.json')
    c['project']=RUN/'corrected'
    meta=prepare(c)
    with tempfile.TemporaryDirectory() as td:
        tr=make_trainer(c,Path(td),START+101,prepared=True)
        resume(tr,c)
        trace=[]
        base=tr.loss_computer
        def record(pkg,cam,t):
            out=base(pkg,cam,t)
            trace.append([t,int(cam.image_name),float(out['total'].detach())])
            return out
        tr.loss_computer=record
        tr.test_iterations=[];tr.save_iterations=[START+101]
        ctl=install(tr,OUT/'metrics/semantic_scan24_smoke.csv')
        try:tr.run()
        finally:tr.cleanup()
        assert (Path(td)/'gs_model/gs_30101.ply').exists()
        assert [r[0] for r in trace]==list(range(START+1,START+102))
        assert sorted(set(t[1] for t in trace))==sorted(TRAIN)
        assert np.isfinite([r[2] for r in trace]).all() and not tr.gaussians.get_semantic.requires_grad
        assert ctl.summary()['events']==1 and digest(MODEL)==meta['source_sha256']
        report=dict(**tr.cfg['warm_start'],start=trace[0][0],end=trace[-1][0],points=tr.gaussians.num_points,
                    all_losses_finite=True,event=ctl.summary(),original_unchanged=True)
        (OUT/'metrics/semantic_scan24_smoke.json').write_text(json.dumps(report,indent=2))
        print(report)
if __name__=='__main__':smoke()
