"""Evaluation-only 18 held-out camera views, with one fixed local field per teacher.
No semantically conditioned optimizer or label access in this program.
"""
import gc,tempfile,hashlib,sys,csv,statistics
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import render9_train as r
import render9_pack as pack
from render9_backend import overlay
ROOT=r.ROOT
MEASURES=('cosine_zero','cosine_known','weighted','valid','mass','fgt','fcf','radial_residual')
MODES=('trust_rgb','rawlocal','direction','trust')
@torch.no_grad()
def assess(sc,S,td):
    t,R=r.boot(sc,td,S)
    m=R.m
    fn=overlay()
    params=r.parameters(m)
    ans=[]
    for name in r.TEACHERS:
        key=sc+'_'+name
        proof=next(x for x in r.read(ROOT/'metrics/render9_local.csv')if x['scene']==sc and x['teacher']==name)
        field=np.load(r.TMP/f'local/{key}.npy')
        assert r.digest(field)==proof['sha']
        m._semantic=torch.from_numpy(field).cuda()
        src=ROOT/f'models/general9/local/{key}.npz'
        assert hashlib.sha256(src.read_bytes()).hexdigest()==proof['basis']
        with np.load(src)as basis:
            maps={v:r.representation(name,sc,v,basis,assessment=True)[0]for v in r.plan[sc]['test']}
        assert not set(maps)&set(t.views)
        for mode in MODES:
            arm=mode if mode.endswith('_rgb')else f'{mode}_{name}'
            test={int(x['view']):x for x in r.read(ROOT/f'render/{sc}/{arm}.csv')if x['click']=='1'}
            assert set(test)==set(maps)
            if mode!='trust_rgb':assert all(q['feature_sha']==proof['sha']for q in test.values())
            with np.load(r.TMP/f'results/{arm}/{sc}.npz')as z:
                for k,p in zip(r.KEYS,params):
                    p.copy_(torch.from_numpy(z[k]))
            for v,grid in maps.items():
                c=R.camera(v)
                gt=F.interpolate(grid[None].cuda(),size=(c.image_height,c.image_width),mode='bilinear',align_corners=False)[0].contiguous()
                c._semantic_cuda_cache=gt
                try:out=fn(c,m,R.pipe,R.bg)
                finally:c._semantic_cuda_cache=None;R.cam.clear()
                a=out['rend_alpha'][0]
                # Confirms exact training endpoint and camera; independent of frozen semantics.
                assert r.digest(a.cpu().numpy())==test[v]['alpha_sha']
                z=out['frozen_render']
                valid=(z.norm(dim=0)>1.e-6)&(gt.norm(dim=0)>1.e-6)
                direction=F.normalize(z,dim=0)
                target=F.normalize(gt,dim=0)
                score=(direction*target).sum(0)*valid
                grad=(score*direction-target)*valid
                radial=(grad*direction).sum(0).abs()
                ans.append(dict(scene=sc,teacher=name,arm=mode,view=v,sha=proof['sha'],cosine_zero=float(score.mean()),
                    cosine_known=float(score.sum()/valid.sum()),weighted=float((score*a).sum()/a.sum()),
                    valid=float(valid.float().mean()),mass=float(z.norm(dim=0).mean()),fgt=float(out['rend_fgt_dist'].mean()),
                    fcf=float(out['rend_fcf_dist'].mean()),radial_residual=float(radial.max())))
                del out,a,gt,grad,score,target,direction,z,radial
    return ans
def summary(rows):
    out=[]
    for mode in MODES:
        for teacher in (*r.TEACHERS,'four'):
            a=[x for x in rows if x['arm']==mode and (x['teacher']==teacher or teacher=='four')]
            vals={}
            for k in MEASURES:
                vals[k]=statistics.mean(statistics.mean(q[k]for q in a if q['scene']==sc)for sc in r.plan)
            out.append(dict(mode=mode,teacher=teacher,model_views=len(a),**vals))
            if teacher=='four':print(mode,vals)
    return out
if __name__=='__main__':
    S,driver=r.device();rows=[]
    torch.set_num_threads(1)
    for sc in r.plan:
        with tempfile.TemporaryDirectory(dir=r.TMP)as td:rows.extend(assess(sc,S,Path(td)))
        print('assessed',sc,len(rows),flush=True)
        gc.collect();torch.cuda.empty_cache()
    assert len(rows)==18*4*len(MODES)
    r.atomic_rows(ROOT/'metrics/render9_semantic_views.csv',rows)
    r.atomic_rows(ROOT/'metrics/render9_semantic.csv',summary(rows))
