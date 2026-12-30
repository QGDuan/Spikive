"""Leave one training camera out of feature fusion on a fixed FHGS geometry.
The dimensionality-reduction bases are frozen throughout, not refit on each fold.
No hard labels or evaluation queries are loaded.
"""
import math,time,os,argparse,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from data15 import SCENES,FIELDS,OUT,SimpleNamespace,read,dump,sha,meta,ply,cameras
from cuda_check import from_ply,mkcam
from render9_backend import overlay
import lift15
HERE=Path(__file__).resolve().parent
RAM=Path(os.environ['RAM17'])
LOCAL=Path(os.environ['FBASE'])
MET=HERE/'metrics'
NAMES=('plain','legacy','units','peer','sigmoid','rational','power','sh3')
C=.85
S=100.
GAMMA=math.log(.5)/math.log((1+C)/2)
def grid(s,t,v):
    b=LOCAL if t.startswith('sam')else RAM/'feature'
    return b/f'grids32/{t}/{s}/{v}.npy'
def refs(t):
    old=read(OUT/f'gsn-v15/feature/metrics/{t}_train_test.csv')
    now=read((MET if t.startswith('sam')else HERE.parent/'train/metrics')/f'{t}_train.csv')
    expected={(r['scene'],int(r['view'])):r for r in old if r['subset']=='train'}
    assert len(now)==len(expected)==120
    for a in now:
        b=expected[a['scene'],int(a['view'])]
        assert all(a[k]==b[k]for k in ('weight','rgb','native','encoder','grid','projection','mean','H','W','height','width')),a
    return expected
def gpu(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
def values(s,t,ref,d):
    n=d['peak'].shape[1]
    f=torch.zeros((n,len(d['views']),32),device='cuda')
    checks={}
    for q,v in enumerate(d['views']):
        r=ref[s,int(v)]
        h,w=d['size'][q]
        a=np.load(grid(s,t,v))
        assert (h,w)==(int(r['height']),int(r['width']))
        assert sha(a)==r['grid'] and a.shape[0]==32 and np.isfinite(a).all()
        checks[int(v)]=sha(a)
        uv=(gpu(d['xy'][q])+.5)*2/gpu([w,h])-1
        obs=F.grid_sample(gpu(a)[None],uv[None,None],padding_mode='border',align_corners=False)[0,:,0].T
        f[:,q]=F.normalize(obs,dim=1)
    peak=gpu(d['peak'].T).contiguous()
    surface=gpu(d['surface'].T).contiguous()
    assert peak.max()<=1 and peak.min()>=0 and surface.min()>=0 and surface.max()<=255
    good=(peak>0)&(f.square().sum(-1)>.5)
    return f,peak*good,surface*good,checks
def fuse(q,p,b,directions):
    # q[N,T,32], T=14 training observations. The query camera provides a
    # direction only in the optional angular condition; no query samples.
    N,T,D=q.shape
    assert p.shape==(N,T) and directions.shape==(N,T)
    opt=(b+.5*p)/255.
    unit=b/255.+.5*p
    def pool(w):return torch.bmm(w[:,None,:],q).squeeze(1)
    def cos(v):return torch.bmm(q,F.normalize(v,dim=1)[:,:,None]).squeeze(2).clamp(-1.,1.)
    legacy=cos(pool(opt))
    total=pool(unit)
    current=cos(total)
    # Peer energy excludes the current observation. For a one-view cell, its
    # single supported direction remains unchanged under every kernel.
    peer=total[:,None,:]-unit[:,:,None]*q
    c=(F.normalize(peer,dim=-1)*q).sum(-1).clamp(-1,1)
    c=torch.where((p>0).sum(1,keepdim=True)>1,c,1.)
    # Normalize in log space. No extra temperature or absolute logit floor.
    sig=F.logsigmoid(S*(c-C))
    sig=sig-sig.masked_fill(p<=0,-torch.inf).amax(1,keepdim=True).nan_to_num(neginf=0.)
    sigmoid=unit*sig.masked_fill(p<=0,-torch.inf).exp()
    power=unit*((1+c)*.5).pow(GAMMA)
    rational=unit/(1+(1-c)/(1-C))
    w=torch.stack((opt,opt*(legacy-1).exp(),unit*(current-1).exp(),unit*(c-1).exp(),
                  sigmoid,rational,power,unit*(c-1).exp()*directions),dim=1)
    out=torch.bmm(w,q)
    return F.normalize(out,dim=-1),w.sum(-1).square()/w.square().sum(-1).clamp_min(1e-24)
def build(f,p,b,xyz,cam,held):
    assert len(cam)==15
    keep=torch.as_tensor([j for j in range(15)if j!=held],device='cuda')
    assert len(keep)==14 and held not in keep.tolist()
    result=torch.empty((len(f),len(NAMES),32),device='cuda')
    support=torch.empty((len(f),len(NAMES)),device='cuda')
    for a in range(0,len(f),32768):
        sl=slice(a,a+32768)
        rays=F.normalize(cam[None,:,:]-xyz[sl,None,:],dim=-1)
        d=((1+(rays[:,keep]*rays[:,held,None,:]).sum(-1).clamp(-1,1))*.5).pow(3)
        out,eff=fuse(f[sl][:,keep],p[sl][:,keep],b[sl][:,keep],d)
        result[sl]=out;support[sl]=eff
    return result,support
def teacher_grid(s,t,v,h,w):
    ref=F.interpolate(gpu(np.load(grid(s,t,v)))[None],size=(h,w),mode='bilinear',align_corners=False)[0]
    ref=F.normalize(ref,dim=0)
    d=torch.zeros((h,w),device='cuda')
    d[:,:-1]+=(1-(ref[:,:,:-1]*ref[:,:,1:]).sum(0)).clamp_min(0)
    d[:-1]+=(1-(ref[:,:-1,:]*ref[:,1:,:]).sum(0)).clamp_min(0)
    return ref,d
def avg(y,w):return (y*w).sum()/w.sum().clamp_min(1e-12)
def evaluate(m,fn,root,view,s,t,v,hold,result,support,obs,weight):
    camera=mkcam(root,view)
    h,w=view[2],view[1]
    camera._semantic_cpu=camera._semantic_cuda_cache=torch.zeros((32,h,w),device='cuda')
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    bg=torch.zeros(3,device='cuda')
    ref,d=teacher_grid(s,t,v,h,w)
    rows=[]
    alpha0=rgb0=None
    # Evaluation uses fixed denominators; unseen predictions score zero.
    for k,name in enumerate(NAMES):
        x=result[:,k,:].contiguous()
        m._semantic=x
        assert not m._semantic.requires_grad
        render=fn(camera,m,pipe,bg)
        alpha=render['rend_alpha'][0]
        rgb=render['render']
        if k==0:
            alpha0=alpha;rgb0=rgb
            metric_w=alpha*ref.square().sum(0).gt(.5)
            assert float(metric_w.sum())>0
            rgb_digest=sha(rgb.cpu().numpy())
            alpha_digest=sha(alpha.cpu().numpy())
        else:
            assert torch.equal(alpha0,alpha) and torch.equal(rgb0,rgb)
        y=F.normalize(render['frozen_render'],dim=0)
        similarity=(y*ref).sum(0).clamp(-1.,1.)
        point=(x*obs).sum(-1).clamp(-1.,1.)
        valid=y.square().sum(0)>.5
        gs=x.square().sum(1)>.5
        score=torch.stack([avg(similarity,metric_w),avg(similarity,metric_w*d),avg(valid.float(),metric_w),
           avg(point,weight),avg(gs.float(),weight),avg(support[:,k],weight),metric_w.sum(),weight.sum()])
        assert torch.isfinite(score).all(), (name,score,x.isfinite().all(),y.isfinite().all(),alpha.isfinite().all(),support[:,k].isfinite().all())
        cols='pixel_cos detail_cos pixel_coverage gaussian_cos gaussian_coverage effective_views alpha_mass peak_mass'.split()
        rows.append(dict(scene=s,teacher=t,view=int(v),leave=int(hold),mode=name,h=h,w=w,
                    **dict(zip(cols,score.cpu().tolist())),rgb=rgb_digest,alpha=alpha_digest))
        del render,y
    return rows
def run(sc,t,fun,fn,one=False):
    start=time.monotonic()
    tag=sc+'_'+t
    p=RAM/f'ply/{sc}/{t}.ply'
    info=meta(p)
    assert (sc,t)==(info['scene'],info['teacher'])
    _,x=ply(p)
    ref=refs(t)
    root,cams,train,held,views,photos=cameras(sc)
    assert len(views)==15 and set(views).issubset(train) and set(views).isdisjoint(held)
    d=lift15.rays(sc,x,fun)
    assert views==d['views'].tolist()
    f,peak,surface,checks=values(sc,t,ref,d)
    g=from_ply(p,3)
    assert sha(g._semantic.cpu().numpy())==info['feature_sha']
    centers=gpu(np.stack([-cams[v][5]@cams[v][4]for v in views]))
    rows=[]
    for j,v in enumerate(views):
        pred,count=build(f,peak,surface,g._xyz,centers,j)
        rows+=evaluate(g,fn,root,cams[v],sc,t,v,j,pred,count,f[:,j],peak[:,j])
        del pred,count
        if one:break
    if one:print(rows[0],flush=True);return
    assert len(rows)==len(NAMES)*15
    dest=MET/'views'/tag
    dump(dest.with_suffix('.csv'),rows)
    result=dict(scene=sc,teacher=t,geometry=info['geometry_sha'],feature=info['feature_sha'],ply=info['ply_sha'],
          weight=ref[sc,views[0]]['weight'],teacher_grids=checks,source=[int(v)for v in views],
          observations={k:sha(a)for k,a in d.items()},sha=sha(dest.with_suffix('.csv').read_bytes()),
          peak=float(peak.max()),mean_peak=float(peak[peak>0].mean()),mean_surface=float(surface[peak>0].mean()/255),
          train_s=time.monotonic()-start,gpu_MiB=torch.cuda.max_memory_allocated()/2**20,
          reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    dest.with_suffix('.json').write_text(json.dumps(result,indent=1))
    print(tag,round(result['train_s'],3),int(result['reserved_MiB']),round(rows[0]['pixel_cos'],5),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--one',action='store_true')
    p.add_argument('--scenes',nargs='+',choices=SCENES,default=SCENES);p.add_argument('--teachers',nargs='+',choices=FIELDS,default=FIELDS)
    p.add_argument('--resume',action='store_true');cfg=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(5.25*2**30/torch.cuda.get_device_properties(0).total_memory)
    fun=lift15.build();fn=overlay()
    with torch.inference_mode():
        for s in cfg.scenes:
            for t in cfg.teachers:
                if cfg.resume and (MET/f'views/{s}_{t}.json').is_file():continue
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                run(s,t,fun,fn,cfg.one)
