"""Frozen-feature transfer through the original 32-channel CUDA FHGS objective."""
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from archive5 import rebuild
from grid7 import image, plan, ROOT, TMP, V6
from probe7 import assign
from render6_apply import digest
from table6 import read, write
from teacher6 import Teacher6, BASE

ROOT8=Path(__file__).resolve().parents[1]
WORK=ROOT8/'render/runs'
STEPS=180
NAMES=['sam1','sam2','dinov3','radio']
ARMS=['rgb']+NAMES+[m+suffix for suffix in ('_input','_refine') for m in NAMES]
def capture(tensor,dst):
 arr=(tensor.detach().clamp(0,1).permute(1,2,0).cpu().numpy()*255).round().astype('u1')
 Image.fromarray(arr).save(dst,compress_level=2)

def fp(t):
    return digest(t.detach().cpu().numpy())


def run(sc, temp, steps, arms):
    start = time.monotonic()
    t = Teacher6(sc)
    cfg = plan[sc]
    train, hold = cfg["train"], cfg["test"]
    assert t.n == cfg["n"] and t.views == train and t.meta["eval_views"] == hold
    assert len(train)==15 and not set(train).intersection(hold)
    project = Path(t.cfg["project"])
    sys.path[:0] = [str(project), str(project / "libs")]
    import score_rbf as S
    driver = S.setup_device()
    torch.cuda.set_per_process_memory_fraction((4 * 2**30) / torch.cuda.get_device_properties(0).total_memory)
    from utils.training import ssim
    ply = temp / "base.ply"
    with zipfile.ZipFile(t.path) as z:
        ply.write_bytes(rebuild(z))
    (temp/"config.json").write_text(json.dumps(dict(t.cfg, model=str(ply))))
    R = S.Renderer(temp)
    import non_diff_mechanism
    module = Path(non_diff_mechanism._C.__file__)
    assert project in module.parents and R.m.active_sh_degree==3
    kernel = hashlib.sha256(module.read_bytes()).hexdigest()
    m = R.m
    with torch.no_grad(), np.load(BASE / "models" / f"aligned_dc_relief_{sc}.npz") as data:
        m._features_dc.copy_(torch.from_numpy(data["dc"].reshape(-1,1,3)))
    assert fp(m._semantic)==t.meta["feature_sha256"]
    xyz, scale, quat = m._xyz, m._scaling, m._rotation
    params = (xyz, scale, quat, m._features_dc)
    init = [x.detach().clone() for x in params]
    fixed = (m._features_rest, m._opacity, m._snn_sh_weights, m._snn_thresholds)
    fixed_before = [fp(x) for x in fixed]
    assert not any(x.requires_grad for x in fixed)
    rng = np.random.default_rng(24)
    order = sum([rng.permutation(train).tolist() for _ in range((steps+14)//15)], [])[:steps]
    order_sha = digest(np.asarray(order, dtype='<i4'))
    assert set(order).issubset(train) and not set(order).intersection(hold)
    # Normalise translation by the cameras' spatial scale, using only training poses.
    centers = torch.stack([R.camera(i).camera_center for i in train])
    radius = float((centers-centers.mean(0)).norm(dim=1).max())*1.1
    assert radius>0
    pics = {}
    for v in train+hold:
        with Image.open(R.c['workspace'] / "images_undistorted" / R.v[v][0]) as im:
            rgb = np.array(im.convert("RGB"), dtype='f4') / 255
        pics[v] = torch.from_numpy(rgb).permute(2,0,1).contiguous().cuda()
    def project_view(v, grid=None):
        camera = R.camera(v)
        h,w = pics[v].shape[1:]
        if grid is None:
            pixels = torch.zeros((32,h,w), device="cuda")
        else:
            pixels = F.interpolate(grid.cuda()[None], (h,w), mode="bilinear", align_corners=False)[0].contiguous()
        camera._semantic_cuda_cache = pixels
        try:
            return R.render(camera, m, R.pipe, R.bg)
        finally:
            camera._semantic_cuda_cache = None

    @torch.no_grad()
    def score(v,label):
        out = project_view(v)
        a = out["rend_alpha"]
        y = out["render"].clamp(0,1)
        ref = pics[v]
        prefix=ROOT8/'render/pictures'/f'{sc}_{v}'
        capture(y,str(prefix)+'_'+label+'.png')
        if label=='start':capture(ref,str(prefix)+'_photo.png')
        return dict(edge=float(((y[:,1:]-y[:,:-1])-(ref[:,1:]-ref[:,:-1])).abs().mean()/2+((y[:,:,1:]-y[:,:,:-1])-(ref[:,:,1:]-ref[:,:,:-1])).abs().mean()/2),psnr=float(-10*torch.log10((y-ref).square().mean())),
                    ssim=float(ssim(y,ref)),mae=float((y-ref).abs().mean()),
                    coverage=float((a>=.5).float().mean()),alpha_sha256=fp(a))

    originals = {v:score(v,"start") for v in hold}
    calibrated = {int(r['view']):r for r in read(V6/'render/views.csv')
                  if r['method']=='v5' and r['scene']==sc and r['subset']=='held'}
    for v,r in originals.items():
        assert r['alpha_sha256']==calibrated[v]['alpha_sha256']
        assert abs(r['psnr']-float(calibrated[v]['psnr']))<1e-4
    rows, diagnostics, checks = [], [], []
    print(sc, 'V5 matched', t.n, 'scale', radius, 'views', hold, 'start',time.monotonic()-start, flush=True)
    for arm in arms:
        folder=WORK/arm;folder.mkdir(exist_ok=True)
        if (folder/f'{sc}_checks.csv').is_file():continue
        rows=[];diagnostics=[];checks=[]
        then = time.monotonic()
        name=arm.split('_')[0]
        method=name+('_full' if name.startswith('sam')else '_pc32')
        improved='_'in arm
        project_grad=arm.endswith('_refine')
        with torch.no_grad():
            for x,base in zip(params,init):
                x.copy_(base)
                x.requires_grad_(True)
                x.grad = None
            assert all(torch.equal(x,base) for x,base in zip(params,init))
        if arm == "rgb":
            f = np.zeros((t.n,32),dtype='f4')
            grids = {v:None for v in train}
        else:
            if improved:
                from refine8 import field
                f,grids=field(sc,name)
            else:f=assign(sc,method)
            assert f.shape==(t.n,32) and np.isfinite(f).all()
            if not improved:grids = {}
            for v in ([] if improved else train):
                g, shape = image(method,sc,v)
                assert tuple(shape)==tuple(pics[v].shape[-2:]) and g.shape[0]==32
                grids[v]=g.contiguous()
        m._semantic = torch.from_numpy(f).cuda()
        feature = digest(f)
        valid = int((np.linalg.norm(f,axis=1)>1.e-6).sum())
        del f
        assert not m._semantic.requires_grad and feature==fp(m._semantic)
        opt = torch.optim.Adam([dict(params=[x],lr=lr) for x,lr in zip(params,[1.6e-6*radius,5.e-4,1.e-4,.0015])],
                               eps=1.e-10, foreach=False)
        torch.cuda.reset_peak_memory_stats()
        for step,v in enumerate(order,1):
            opt.param_groups[-1]['lr']=.0015*(.1+.9*np.cos(np.pi/2*(step-1)/steps)**2)
            opt.zero_grad(set_to_none=True)
            out = project_view(v,grids[v])
            y = out['render']
            target = pics[v]
            rgb = .8*((y-target).square()+(8./255)**2).sqrt().mean() + .2*(1-ssim(y,target))
            fg, fc = out['rend_fgt_dist'].mean(), out['rend_fcf_dist'].mean()
            sem = .025*(fg+fc)
            loss = rgb + sem if arm!='rgb' else rgb
            diag = (step<=15 or step>steps-15)
            if (diag or project_grad) and arm!='rgb':
                # Separate VJP on the same forward. No step, state or gradient accumulation.
                gs = torch.autograd.grad(sem, params[:3], retain_graph=True)
            loss.backward()
            if diag:
                with torch.no_grad():
                    a = out['rend_alpha']
                    valid_ray = a>=.5
                    rate = out['rend_fgt_dist']/a.clamp_min(1.e-6)
                    nvalid = valid_ray.sum().clamp_min(1)
                    if arm=='rgb':
                        gs = [torch.zeros_like(x) for x in params]
                    rec = dict(scene=sc,method=arm,step=step,view=v,rgb=float(rgb),
                               fgt=float(fg),fcf=float(fc),alpha=float(a.mean()),coverage=float(valid_ray.float().mean()),
                               low=float(((rate<=.1)&valid_ray).sum()/nvalid) if arm!='rgb' else '',
                               high=float(((rate>=1.9)&valid_ray).sum()/nvalid) if arm!='rgb' else '')
                    for key,x,g in zip(('xyz','scale','rotation'),params,gs):
                        gr = x.grad-g
                        gnorm, rnorm = g.norm(),gr.norm()
                        rec['sem_'+key]=float(gnorm)
                        rec['rgb_'+key]=float(rnorm)
                        rec['cos_'+key]=float((g*gr).sum()/(gnorm*rnorm).clamp_min(1.e-30)) if arm!='rgb' else ''
                    rec['projected']=project_grad
                    diagnostics.append(rec)
                    del gr,g,x,gnorm,rnorm,a,rate,valid_ray
            if project_grad:
                # Priority to photometry. Per GS and parameter block, project the
                # semantic gradient onto the half space of RGB descent, and cap
                # its norm by the matching RGB norm. No test-derived scale.
                with torch.no_grad():
                    for x,g in zip(params[:3],gs):
                        gr=x.grad-g
                        a2=gr.square().sum(1,keepdim=True)
                        dot=(g*gr).sum(1,keepdim=True)
                        residual=g-gr*(dot.clamp_max(0)/a2.clamp_min(1.e-30))
                        corrected=residual*(a2/residual.square().sum(1,keepdim=True).clamp_min(1.e-30)).clamp(max=1.).sqrt()
                        x.grad.copy_(gr+corrected)

            if diag or project_grad:del gs
            opt.step()
            del loss, rgb, sem, fg, fc, out, y
        torch.cuda.synchronize()
        assert all(x.grad is None for x in fixed) and [fp(x) for x in fixed]==fixed_before
        assert m._semantic.grad is None and not m._semantic.requires_grad
        after_feature = fp(m._semantic)
        assert after_feature==feature
        assert all(torch.isfinite(x).all() for x in params)
        shift = float((xyz.detach()-init[0]).norm(dim=1).mean()/radius)
        assert shift>0
        after = {v:score(v,arm) for v in hold}
        for v in hold:
            rec = dict(scene=sc,method=arm,view=v)
            for key,a in originals[v].items():
                rec['start_'+key]=a
                rec['end_'+key]=after[v][key]
                if key!='alpha_sha256':
                    rec['delta_'+key]=after[v][key]-a
            rows.append(rec)
        elapsed = time.monotonic()-then
        peak = torch.cuda.max_memory_allocated()/2**20
        checks.append(dict(scene=sc,method=arm,steps=steps,n=t.n,valid=valid,train=len(train),test=len(hold),
                           order_sha256=order_sha,initial_feature_sha256=feature,final_feature_sha256=after_feature,
                           geometry_dc=True,sh_rest_opacity_snn_frozen=True,scale=radius,
                           relative_motion=shift,seconds=elapsed,peak_mib=peak,kernel_sha256=kernel))
        print(sc,arm,'elapsed',round(elapsed,2),'peak MiB',round(peak),'mean dPSNR',
              np.mean([x['delta_psnr'] for x in rows if x['method']==arm]),flush=True)
        target=TMP/'geo'/arm
        target.mkdir(exist_ok=True,parents=True)
        file=target/f'{sc}.npz'
        with file.with_suffix('.tmp').open('wb') as stream:
            np.savez(stream,**{k:x.detach().cpu().numpy()for k,x in zip(('xyz','scale','quat','dc'),params)})
        file.with_suffix('.tmp').replace(file)
        for k,r in zip(('views','gradients','checks'),(rows,diagnostics,checks)):write(folder/f'{sc}_{k}.csv',r)
        del grids,opt
        gc.collect()
        torch.cuda.empty_cache()
    return rows,diagnostics,checks


if __name__=='__main__':
    torch.set_num_threads(1)
    names=sys.argv[2:]or ARMS
    assert set(names)<=set(ARMS)
    with tempfile.TemporaryDirectory(dir=TMP)as p:run(sys.argv[1],Path(p),STEPS,names)
