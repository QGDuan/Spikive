"""Read-only appearance replay of scan24 on the same calibrated 17 views.

Uses the corrected training rasterizer, one camera at a time. The existing
evaluation polygons only split errors into window support and background.
No clicks, masks, or renderings from here are supplied to any training stage.
"""
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import sys
import numpy as np
import torch
import cv2
from plyfile import PlyData
from resume24 import OUT, RUN, TRAIN, EVAL, MODEL, SOURCE, ROOT, digest

project=RUN/'corrected'
sys.path[:0]=[str(project),str(project/'libs')]
from dtu_scene import inputs
from cuda_check import from_ply,mkcam
from core.renderer import render
import non_diff_mechanism

def psnr(mse):
    return -10.*np.log10(max(1.e-16,mse))

def metadata(path):
    params=PlyData.read(path)['vertex'].data
    gf=from_ply(path,3)
    assert len(gf.get_xyz)==len(params)
    fields=gf.construct_list_of_attributes()
    assert list(params.dtype.names)==fields
    count=0
    for block in gf._prepare_ply_data():
        for col in block.T:
            assert np.array_equal(col,params[fields[count]])
            count+=1
    assert count==110
    return gf

@torch.no_grad()
def replay():
    assert str(project) in non_diff_mechanism._C.__file__
    for f in ('images.bin','cameras.bin'):
        assert digest(SOURCE/f)==digest(ROOT/f)
    images=ROOT/'images_undistorted'
    original=RUN/'scenes/scan24/scene/images_undistorted'
    for t in TRAIN+EVAL:
        name=f'{t:04d}.png'
        assert digest(images/name)==digest(original/name)
    _,_,records=inputs(dict(project=project,workspace=SOURCE,model=MODEL))
    v={int(Path(rec[0]).stem):rec for rec in records}
    assert len(records)==49
    params=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    eval_poly=json.loads((OUT.parent/'gsn-interactive/code/panes.json').read_text())['test']
    bg=torch.zeros(3,device='cuda')
    models={'old':MODEL}
    for name in ['control','guided','anchored']:
        root=RUN/'adaptive'/name/'scan24'
        if (root/'success.json').exists():
            models[name]=root/'gs_model/gs_35000.ply'
            assert digest(models[name])==json.loads((root/'success.json').read_text())['model_sha256']
    archive={}
    rows=[]
    for name,path in models.items():
        digest_once=digest(path)
        prior=OUT/f'metrics/results_{name}_scan24.csv'
        expected={}
        if prior.is_file():
            with prior.open(encoding='utf-8-sig') as f:
                expected={int(r['view']):float(r['psnr']) for r in csv.DictReader(f)}
        model=metadata(path)
        for t in EVAL+TRAIN:
            cam=mkcam(ROOT,v[t])
            gt=cv2.imread(str(images/f'{t:04d}.png'))[:,:,::-1].copy().astype('f4')/255.
            assert gt.shape[:2]==(cam.image_height,cam.image_width)
            model.active_sh_degree=3
            result=render(cam,model,params,bg)
            rgb=result['render'].clamp(0,1).permute(1,2,0).cpu().numpy()
            a=result['rend_alpha'][0].cpu().numpy()
            assert np.isfinite(rgb).all() and np.isfinite(a).all()
            del result
            model.active_sh_degree=0
            dc=render(cam,model,params,bg)['render'].clamp(0,1).permute(1,2,0).cpu().numpy()
            err=((rgb-gt)**2).mean(-1)
            if name=='old':archive[t]=(rgb,a,err)
            rgb0,a0,e0=archive[t]
            factor=(a/np.maximum(.001,a0))[:,:,None]
            # Diagnostic physical decomposition under black-background compositing.
            # Where both alphas are non-negligible, alpha times mean color = RGB.
            common=(a>.05)&(a0>.05)
            erra=((rgb0*factor-gt)**2).mean(-1)
            errc=((rgb/np.maximum(factor,.001)-gt)**2).mean(-1)
            delta=err-e0
            envelope=np.zeros(a.shape,'uint8')
            if t in EVAL:
                for pts in eval_poly[str(t)]:cv2.fillPoly(envelope,[np.array(pts,'i4').reshape(-1,2)],1)
            win=envelope.astype(bool)
            score=float(-10*np.log10(np.mean((rgb-gt)**2)))
            if t in expected:
                assert abs(score-expected[t])<.002,(t,score,expected[t])
            share=lambda sel:float(delta[sel].sum()/delta.sum()) if abs(delta.sum())>1.e-8 else 0.
            row=dict(arm=name,n=len(model.get_xyz),view=t,subset='eval' if t in EVAL else 'train',
                     model_sha256=digest_once,
                     psnr=score,dc_psnr=psnr(np.mean((dc-gt)**2)),
                     mean_alpha=a.mean(),coverage=(a>=.5).mean(),
                     mean_abs_alpha_delta=np.abs(a-a0).mean(),mean_abs_rgb_delta=np.abs(rgb-rgb0).mean(),
                     common_fraction=common.mean(),common_psnr=psnr(err[common].mean()),
                     common_old_psnr=psnr(e0[common].mean()),
                     common_old_color_new_alpha_psnr=psnr(erra[common].mean()),
                     common_new_color_old_alpha_psnr=psnr(errc[common].mean()),
                     lost_coverage=((a<.5)&(a0>=.5)).mean(),gained_coverage=((a>=.5)&(a0<.5)).mean(),
                     lost_coverage_error_share=share((a<.5)&(a0>=.5)),
                     alpha_change_gt_005_fraction=(np.abs(a-a0)>.05).mean(),
                     alpha_change_gt_005_error_share=share(np.abs(a-a0)>.05),
                     window_fraction=win.mean(),window_psnr=psnr(err[win].mean()) if win.any() else '',
                     other_psnr=psnr(err[~win].mean()),window_error_share=share(win))
            rows.append(row)
            del cam
        del model
    out=OUT/'metrics/semantic_scan24_psnr.csv'
    temp=out.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    temp.replace(out)
    for name in models:
        for subset in ('train','eval'):
            items=[r for r in rows if r['arm']==name and r['subset']==subset]
            keys=[k for k,x in items[0].items() if k not in ('arm','subset','n','view','model_sha256') and x!='']
            print(name,subset,{k:round(float(np.mean([r[k] for r in items])),5) for k in keys})
    print('Peak allocated GPU memory (MiB)',torch.cuda.max_memory_allocated()/2**20)

if __name__=='__main__':replay()
