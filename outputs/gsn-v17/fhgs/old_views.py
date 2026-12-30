"""Predict old, non-training camera features from all 15 training inputs.
The held camera's position is given to the SH3 condition. No held image
features, exposure, prompts or segmentation labels enter fusion or rendering.
"""
import sys
from project import *
def reconstruct(f,peak,surface,xyz,centers,query):
    result=torch.empty((len(f),len(NAMES),32),device='cuda')
    for i in range(0,len(f),32768):
        sl=slice(i,i+32768)
        in_dir=F.normalize(centers[None,:,:]-xyz[sl,None,:],dim=-1)
        out_dir=F.normalize(query[None,None,:]-xyz[sl,None,:],dim=-1)
        d=((1+(in_dir*out_dir).sum(-1).clamp(-1,1))*.5).pow(3)
        result[sl]=fuse(f[sl],peak[sl],surface[sl],d)[0]
    return result
def evaluate_old(g,fn,root,view,s,t,v,pred,expected):
    cam=mkcam(root,view)
    h,w=view[2],view[1]
    cam._semantic_cpu=cam._semantic_cuda_cache=torch.zeros((32,h,w),device='cuda')
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    bg=torch.zeros(3,device='cuda')
    raw=np.load(LOCAL/f'held/{t}/{s}/{v}.npy')
    assert sha(raw)==expected
    ref=F.normalize(F.interpolate(gpu(raw)[None],size=(h,w),mode='bilinear',align_corners=False)[0],dim=0)
    d=torch.zeros((h,w),device='cuda')
    d[:,:-1]+=(1-(ref[:,:,:-1]*ref[:,:,1:]).sum(0)).clamp_min(0)
    d[:-1]+=(1-(ref[:,:-1,:]*ref[:,1:,:]).sum(0)).clamp_min(0)
    rows=[]
    for k,name in enumerate(NAMES):
        g._semantic=pred[:,k].contiguous()
        out=fn(cam,g,pipe,bg)
        alpha=out['rend_alpha'][0];rgb=out['render']
        if k==0:
            alpha0=alpha;rgb0=rgb
            weight=alpha*ref.square().sum(0).gt(.5)
            assert float(weight.sum())>0
            rgb_sha=sha(rgb.cpu().numpy());alpha_sha=sha(alpha.cpu().numpy())
        else:assert torch.equal(alpha0,alpha) and torch.equal(rgb0,rgb)
        x=F.normalize(out['frozen_render'],dim=0)
        agreement=(x*ref).sum(0).clamp(-1,1)
        score=torch.stack([avg(agreement,weight),avg(agreement,weight*d),avg(x.square().sum(0).gt(.5).float(),weight),weight.sum()])
        assert torch.isfinite(score).all()
        rows.append(dict(scene=s,teacher=t,view=int(v),mode=name,h=h,w=w,**dict(zip(
            'pixel_cos detail_cos pixel_coverage alpha_mass'.split(), score.cpu().tolist())),reference=expected,rgb=rgb_sha,alpha=alpha_sha))
        del out,x
    return rows
def external(sc,t,fun,fn):
    tic=time.monotonic()
    old=read(OUT/f'gsn-v15/feature/metrics/{t}_train_test.csv')
    now=read(MET/f'{t}_test.csv')
    base={(r['scene'],int(r['view'])):r for r in old if r['subset']=='test'}
    assert len(now)==len(base)==18
    for a in now:
        b=base[a['scene'],int(a['view'])]
        assert all(a[k]==b[k]for k in ('weight','rgb','native','encoder','grid','projection','mean','H','W','height','width')),a
    tests=sorted(v for s,v in base if s==sc)
    tag=sc+'_'+t
    p=RAM/f'ply/{sc}/{t}.ply'
    _,x=ply(p)
    root,cams,train,held,views,photos=cameras(sc)
    assert set(tests).issubset(held) and set(tests).isdisjoint(train)
    previous=json.loads((MET/'views'/f'{tag}.json').read_text())
    assert previous['geometry']==meta(p)['geometry_sha'] and previous['source']==views
    d=lift15.rays(sc,x,fun)
    assert previous['observations']=={k:sha(a) for k,a in d.items()}
    f,peak,surface,checks=values(sc,t,refs(t),d)
    g=from_ply(p,3)
    assert sha(g._semantic.cpu().numpy())==previous['feature']
    centers=gpu(np.stack([-cams[v][5]@cams[v][4]for v in views]))
    rows=[]
    for v in tests:
        query=gpu(-cams[v][5]@cams[v][4])
        pred=reconstruct(f,peak,surface,g._xyz,centers,query)
        rows+=evaluate_old(g,fn,root,cams[v],sc,t,v,pred,base[sc,v]['grid'])
        del pred
    assert len(rows)==len(NAMES)*len(tests)
    dest=MET/'old'/tag
    dump(dest.with_suffix('.csv'),rows)
    print(tag,round(time.monotonic()-tic,3),len(tests),round(rows[0]['pixel_cos'],5),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(5.25*2**30/torch.cuda.get_device_properties(0).total_memory)
    fun=lift15.build();fn=overlay()
    with torch.inference_mode():
        for s in SCENES:
            for t in FIELDS:
                if '--resume' in sys.argv and (MET/f'old/{s}_{t}.csv').exists():continue
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                external(s,t,fun,fn)
