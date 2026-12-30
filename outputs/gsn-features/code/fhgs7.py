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

ARMS = ("rgb", "sam1_full", "sam2_full", "dinov3_pc32", "radio_pc32")
WORK = TMP / "fhgs7"
STEPS = 120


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
    torch.cuda.set_per_process_memory_fraction((3 * 2**30) / torch.cuda.get_device_properties(0).total_memory)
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
    params = (xyz, scale, quat)
    init = [x.detach().clone() for x in params]
    fixed = (m._features_dc, m._features_rest, m._opacity, m._snn_sh_weights, m._snn_thresholds)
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
    def score(v):
        out = project_view(v)
        a = out["rend_alpha"]
        y = out["render"].clamp(0,1)
        ref = pics[v]
        return dict(psnr=float(-10*torch.log10((y-ref).square().mean())),
                    ssim=float(ssim(y,ref)),mae=float((y-ref).abs().mean()),
                    coverage=float((a>=.5).float().mean()),alpha_sha256=fp(a))

    originals = {v:score(v) for v in hold}
    calibrated = {int(r['view']):r for r in read(V6/'render/views.csv')
                  if r['method']=='v5' and r['scene']==sc and r['subset']=='held'}
    for v,r in originals.items():
        assert r['alpha_sha256']==calibrated[v]['alpha_sha256']
        assert abs(r['psnr']-float(calibrated[v]['psnr']))<1e-4
    rows, diagnostics, checks = [], [], []
    print(sc, 'V5 matched', t.n, 'scale', radius, 'views', hold, 'start',time.monotonic()-start, flush=True)
    for arm in arms:
        then = time.monotonic()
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
            f = assign(sc,arm)
            assert f.shape==(t.n,32) and np.isfinite(f).all()
            grids = {}
            for v in train:
                g, shape = image(arm,sc,v)
                assert tuple(shape)==tuple(pics[v].shape[-2:]) and g.shape[0]==32
                grids[v]=g.contiguous()
        m._semantic = torch.from_numpy(f).cuda()
        feature = digest(f)
        valid = int((np.linalg.norm(f,axis=1)>1.e-6).sum())
        del f
        assert not m._semantic.requires_grad and feature==fp(m._semantic)
        opt = torch.optim.Adam([dict(params=[x],lr=lr) for x,lr in zip(params,[1.6e-6*radius,5.e-4,1.e-4])],
                               eps=1.e-10, foreach=False)
        torch.cuda.reset_peak_memory_stats()
        for step,v in enumerate(order,1):
            opt.zero_grad(set_to_none=True)
            out = project_view(v,grids[v])
            y = out['render']
            target = pics[v]
            rgb = .8*(y-target).abs().mean() + .2*(1-ssim(y,target))
            fg, fc = out['rend_fgt_dist'].mean(), out['rend_fcf_dist'].mean()
            sem = .025*(fg+fc)
            loss = rgb + sem if arm!='rgb' else rgb
            diag = (step<=15 or step>steps-15)
            if diag and arm!='rgb':
                # Separate VJP on the same forward. No step, state or gradient accumulation.
                gs = torch.autograd.grad(sem, params, retain_graph=True)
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
                    diagnostics.append(rec)
                    del gs,gr,g,x,gnorm,rnorm,a,rate,valid_ray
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
        after = {v:score(v) for v in hold}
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
                           optimizer_geometry_only=True,appearance_opacity_snn_frozen=True,scale=radius,
                           relative_motion=shift,seconds=elapsed,peak_mib=peak,kernel_sha256=kernel))
        print(sc,arm,'elapsed',round(elapsed,2),'peak MiB',round(peak),'mean dPSNR',
              np.mean([x['delta_psnr'] for x in rows if x['method']==arm]),flush=True)
        del grids,opt
        gc.collect()
        torch.cuda.empty_cache()
    return rows,diagnostics,checks


def worker(sc, smoke=False):
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        result = run(sc,Path(td),2 if smoke else STEPS,('sam2_full',) if smoke else ARMS)
    if not smoke:
        for kind, data in zip(('views','gradients','checks'),result):
            write(WORK/f'{sc}_{kind}.csv',data)


def queue(scenes):
    WORK.mkdir(parents=True, exist_ok=True)
    for sc in scenes:
        if (WORK/f'{sc}_checks.csv').is_file():
            continue
        subprocess.run([sys.executable,'-u',__file__,'worker',sc],check=True)


def report():
    """Combine only complete blocks. Check split and model parity before publishing."""
    views, grads, checks = ([r for sc in plan for r in read(WORK/f"{sc}_{name}.csv")]
                            for name in ("views","gradients","checks"))
    assert len(checks)==len(plan)*len(ARMS)==40
    assert len(views)==18*len(ARMS) and len(grads)==30*len(checks)
    assert len({r["kernel_sha256"] for r in checks})==1
    for r in checks:
        assert r["initial_feature_sha256"]==r["final_feature_sha256"] and int(r["steps"])==120
        assert r["appearance_opacity_snn_frozen"]==r["optimizer_geometry_only"]=="True"
        assert float(r["peak_mib"])<3072 and float(r["relative_motion"])>0
    def avg(items,key):
        vals=[float(r[key]) for r in items if r[key]!=""]
        if not vals:
            return ""
        assert np.isfinite(vals).all(),key
        return np.mean(vals)
    for sc in plan:
        seed = [r for r in checks if r["scene"]==sc]
        assert {r['method'] for r in seed}==set(ARMS)
        assert len({(r['order_sha256'],r['n'])for r in seed})==1
        assert len({r["valid"] for r in seed if r["method"]!="rgb"})==1
        prev=[r for r in views if r['scene']==sc]
        assert set(int(x['view']) for x in prev)==set(plan[sc]['test'])
        for v in plan[sc]['test']:
            rows = [r for r in prev if int(r["view"])==v]
            assert len({(r["start_psnr"],r["start_ssim"],r["start_alpha_sha256"])for r in rows})==1
            assert {r["method"] for r in rows}==set(ARMS)
    base={(r["scene"],r["view"]):r for r in views if r["method"]=="rgb"}
    for r in views:
        ref = base[r["scene"],r["view"]]
        for key in ("psnr","ssim","mae","coverage"):
            r["net_"+key]=float(r["end_"+key])-float(ref["end_"+key])
    summary = []
    for scene in [*plan, "all_views"]:
        for arm in ARMS:
            def pick(rows):
                return [r for r in rows if r['method']==arm and (scene=='all_views' or r['scene']==scene)]
            a,b,c=pick(views),pick(grads),pick(checks)
            z=dict(scene=scene,method=arm,nviews=len(a),scenes=len(c),
                   seconds=sum(float(r['seconds'])for r in c),peak_mib=max(float(r["peak_mib"])for r in c))
            for k in ("psnr","ssim","mae","coverage"):
                for kind in ("start","end","delta","net"):
                    key=kind+"_"+k
                    z[key]=avg(a,key)
                z["above_rgb_"+k]=sum(float(r["net_"+k])>0 for r in a)
            z["relative_motion"]=avg(c,"relative_motion")
            for phase,rows in [('start',[r for r in b if int(r['step'])<=15]),
                               ('end',[r for r in b if int(r['step'])>105])]:
                for k in ("rgb","fgt","fcf","alpha","coverage","low","high","sem_xyz","sem_scale","sem_rotation",
                          "rgb_xyz","rgb_scale","rgb_rotation","cos_xyz","cos_scale","cos_rotation"):
                    z[phase+"_train_"+k]=avg(rows,k)
                z[phase+"_ratio_xyz"]=avg(rows,"sem_xyz")/avg(rows,"rgb_xyz")
            summary.append(z)
    for name,items in [("views",views),("checks",checks),("gradients",grads),("summary",summary)]:
        write(ROOT/f"metrics/fhgs_{name}.csv",items)
    for z in summary:
        if z['scene']=='all_views':
            print(z['method'],z['end_psnr'],z['delta_psnr'],z['net_psnr'],z['end_ssim'],z['net_ssim'],z['start_ratio_xyz'])


def activation(calibrate=False):
    """Independent stride-2 evidence for the scalar gate, prior to geometry updates.

    One peak-contribution pixel per visible (Gaussian, training view), split by
    whether this view also donated its frozen feature. Never evaluate masks.
    """
    from transport7 import ob,inputs,workspace
    from grid7 import sample
    torch.set_num_threads(2)
    all_rows = []
    pairs = []
    samples = []
    WORK.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=TMP) as folder:
        td = Path(folder)
        raster = ob.build(td)
        for sc in plan:
            teacher = Teacher6(sc)
            with zipfile.ZipFile(teacher.path) as z:
                (td/'base.ply').write_bytes(rebuild(z))
            cfg = dict(teacher.cfg, workspace=workspace(sc), project=Path(teacher.cfg['project']), model=str(td/'base.ply'))
            scene,_,views=inputs(cfg)
            cams={int(Path(v[0]).stem):v for v in views}
            with np.load(TMP/f'donors/{sc}.npz') as f:
                donors,xy=f['donor'],f['xy']
            features={arm:assign(sc,arm)for arm in ARMS[1:]}
            for v in plan[sc]['train']:
                ids,_,hits=ob.render(raster,scene,cams[v],2,True)
                best=np.zeros(teacher.n,'f4')
                np.maximum.at(best,hits['id'],hits['w'])
                mask=hits['w']==best[hits['id']]
                pixel=np.zeros(teacher.n,'i4')
                pixel[hits['id'][mask]]=hits['pix'][mask]
                idx=np.flatnonzero((best>0)&(donors>=0))
                y,x=np.divmod(pixel[idx],ids.shape[1])
                pos=np.stack((2*x+1,2*y+1),axis=1).astype('f4')
                same=donors[idx]==v
                assert np.array_equal(pos[same],xy[idx[same]])
                del hits
                if calibrate:
                    # One shared sample/permutation for all models, drawn solely
                    # from non-donor observations. Keep natural collisions.
                    rng = np.random.default_rng([24,list(plan).index(sc),v])
                    choose = rng.choice(np.flatnonzero(~same),4096,replace=False)
                    perm = rng.permutation(len(choose))
                    point,uv = idx[choose],pos[choose]
                    assert len(np.unique(point))==4096 and not (donors[point]==v).any()
                    hit = (uv[perm] == uv).all(axis=1)
                    samples.append(dict(scene=sc,view=v,n=4096,available=int((~same).sum()),
                                     repeated_id=int((perm==np.arange(len(perm))).sum()),
                                     repeated_pixel=int(hit.sum()),id_sha256=digest(point),
                                     xy_sha256=digest(uv),permutation_sha256=digest(perm)))
                    batch = []
                    for arm,f in features.items():
                        z,size=image(arm,sc,v)
                        g=F.normalize(sample(z,size,uv),dim=1).numpy()
                        feat=f[point]
                        assert np.allclose(np.linalg.norm(g,axis=1),1.,atol=1.e-5)
                        assert np.allclose(np.linalg.norm(feat,axis=1),1.,atol=1.e-5)
                        batch.append(np.stack((np.sum(g*feat,axis=1),np.sum(g[perm]*feat,axis=1))))
                    pairs.append(np.stack(batch))
                    continue
                for arm,f in features.items():
                    z,size=image(arm,sc,v)
                    g=F.normalize(sample(z,size,pos),dim=1).numpy()
                    feat=f[idx]
                    good=(np.sum(g*g,axis=1)>1.e-12)&(np.sum(feat*feat,axis=1)>1.e-12)
                    cos=np.sum(g*feat,axis=1).astype('f8')
                    act=2/(1+np.exp(100*(cos-.85)))
                    for src,keep in [('donor',same),('cross',~same)]:
                        k=keep&good
                        if not k.any():
                            continue
                        a=act[k]
                        c=cos[k]
                        w=best[idx[k]].astype('f8')
                        low=(a<=.1)
                        high=(a>=1.9)
                        slope=a*(2-a)
                        if src=='donor':
                            assert c.min()>.999
                        all_rows.append(dict(scene=sc,method=arm,view=v,split=src,n=int(k.sum()),
                                invalid=int((keep&~good).sum()),mass=w.sum(),cosine=c.mean(),gate=a.mean(),
                                low=low.mean(),high=high.mean(),middle=(~low&~high).mean(),slope=slope.mean(),
                                w_cosine=np.average(c,weights=w),w_gate=np.average(a,weights=w),
                                w_low=np.average(low,weights=w),w_high=np.average(high,weights=w),
                                w_middle=np.average(~low&~high,weights=w),w_slope=np.average(slope,weights=w)))
            print(sc,'gate samples' if calibrate else 'peak gates',len(samples) if calibrate else len(all_rows),flush=True)
            del features
    if calibrate:
        samples_array = np.stack(pairs)
        assert samples_array.shape==(120,4,2,4096)
        assert np.isfinite(samples_array).all()
        np.save(WORK/'weak.npy', samples_array)
        write(ROOT/'metrics/fhgs_weak_samples.csv', samples)
        return
    write(ROOT/'metrics/fhgs_activation.csv', all_rows)
    summary=[]
    for scene in [*plan,'all']:
        for arm in ARMS[1:]:
            for split in ('donor','cross'):
                subset=[r for r in all_rows if r['method']==arm and r['split']==split and (scene=='all'or scene==r['scene'])]
                rec=dict(scene=scene,method=arm,split=split,views=len(subset))
                rec.update({k:sum(r[k] for r in subset) for k in ['n','mass','invalid']})
                for key in ('cosine','gate','low','high','middle','slope','w_cosine','w_gate','w_low','w_high','w_middle','w_slope'):
                    rec[key]=np.average([r[key]for r in subset],weights=[r['mass' if key.startswith('w_')else'n']for r in subset])
                summary.append(rec)
    write(ROOT/'metrics/fhgs_activation_summary.csv',summary)


def calibration():
    """Cross-fit a monotone scalar probability on weak same-location pairs.

    This does not modify the training kernels. Every observation is predicted
    exactly once by an affine model that saw no example from its scene group.
    """
    from scipy.optimize import minimize
    from scipy.special import expit
    from scipy.stats import rankdata
    rows = read(ROOT/'metrics/fhgs_weak_samples.csv')
    assert [(r['scene'],int(r['view'])) for r in rows]==[(sc,v) for sc in plan for v in plan[sc]['train']]
    pairs=np.load(WORK/'weak.npy', allow_pickle=False)
    assert pairs.shape==(120,4,2,4096)
    groups=np.array(['room+lounge' if r['scene'] in ('room','lounge') else r['scene'] for r in rows])
    holdouts=sorted(set(groups))
    assert len(holdouts)==7

    def fit(train):
        # Linear rescaling is fit on training scores only, purely for conditioning.
        mu=float(train.mean())
        sd=float(train.std())
        x=(train-mu)/sd
        def objective(vec):
            logits=vec[0]*x+vec[1]
            diff=expit(logits)
            diff[:,0]-=1
            logits[:,0]*=-1
            return np.logaddexp(0.,logits).mean(),np.array([(diff*x).mean(),diff.mean()])
        result=minimize(objective,[1.,0.],method='BFGS',jac=True,options={'gtol':1.e-8})
        assert np.isfinite(result.fun) and np.linalg.norm(result.jac)<2.e-6
        k=float(result.x[0])/sd
        b=float(result.x[1])-k*mu
        assert k>0
        return k,-b/k,b,float(np.linalg.norm(result.jac))

    def measure(scores,k,threshold):
        logit=k*(scores-threshold)
        # Stable losses even for |logit| > 100.
        logit[:,0]*=-1
        error=expit(logit)
        return dict(nll=float(np.logaddexp(0.,logit).mean()),brier=float(np.square(error).mean()),
                    fnr=float((scores[:,0]<threshold).mean()),fpr=float((scores[:,1]>=threshold).mean()),
                    balanced_acc=.5*((scores[:,0]>=threshold).mean()+(scores[:,1]<threshold).mean()))

    out=[]
    for model,arm in enumerate(ARMS[1:]):
        values=pairs[:,model].astype(np.float64)
        covered=np.zeros(len(rows),int)
        for group in holdouts:
            hold=groups==group
            covered+=hold
            train,test=values[~hold],values[hold]
            k,threshold,b,grad=fit(train)
            ranks=rankdata(test).reshape(test.shape)
            n=test[:,0].size
            auc=float((ranks[:,0].sum()-n*(n+1)/2)/(n*n))
            rec=dict(method=arm,holdout=group,ntrain=train.size,ntest=test.size,k=k,intercept=b,
                     threshold=threshold,grad=grad,auc=auc,cos_pos=test[:,0].mean(),cos_neg=test[:,1].mean())
            for label,metrics in [('fixed',measure(test,100.,.85)),('fitted',measure(test,k,threshold))]:
                rec.update({label+'_'+name:x for name,x in metrics.items()})
            out.append(rec)
        assert np.array_equal(covered,np.ones_like(covered))
        print(arm,'calibration done',flush=True)
    write(ROOT/'metrics/fhgs_calibration.csv',out)
    summary=[]
    for arm in ARMS[1:]:
        data=[r for r in out if r['method']==arm]
        assert sum(r['ntest']for r in data)==120*4096*2
        for aggregate in ('groups','pairs'):
            q=dict(method=arm,aggregate=aggregate,folds=len(data),ntest=sum(r['ntest']for r in data))
            for key in ('k','threshold'):
                q[key+'_min']=min(r[key]for r in data)
                q[key+'_max']=max(r[key]for r in data)
            for key in ('nll','brier','balanced_acc'):
                sign=1 if key=='balanced_acc' else -1
                q[key+'_wins']=sum(sign*(r['fitted_'+key]-r['fixed_'+key])>0 for r in data)
            for key in ('auc','cos_pos','cos_neg','fixed_nll','fitted_nll','fixed_brier','fitted_brier',
                        'fixed_fnr','fitted_fnr','fixed_fpr','fitted_fpr','fixed_balanced_acc','fitted_balanced_acc'):
                q[key]=np.average([r[key]for r in data],weights=[r['ntest']for r in data] if aggregate=='pairs' else None)
            summary.append(q)
    write(ROOT/'metrics/fhgs_calibration_summary.csv',summary)


if __name__=='__main__':
    if sys.argv[1]=='queue':
        queue(sys.argv[2:] or list(plan))
    elif sys.argv[1]=='calibration':
        calibration()
    elif sys.argv[1]=='sample':
        activation(True)
    elif sys.argv[1]=='activation':
        activation()
    elif sys.argv[1]=='report':
        report()
    elif sys.argv[1] in ('worker','smoke'):
        with (TMP/'scoring.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            worker(sys.argv[2],sys.argv[1]=='smoke')
