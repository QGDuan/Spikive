"""Persistent IDs. RGB-only prefix over all train cameras and fully independent branches.
No evaluation photos in the optimizer. V9 local fixed 32-dimensional point fields.
"""
import argparse,sys,time,hashlib,tempfile,json,gc,math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from r10_pack import ROOT,STORE,V9,SCENES,ARMS,base,restore,field,pack
from grid7 import TMP,plan
from teacher6 import Teacher6
from render6_train import split
from refine8 import representation
from render9_backend import overlay
assert TMP==Path('/dev/shm/gsn10/render')
def device():
    import score_rbf as S
    d=S.setup_device();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(4900*2**20/torch.cuda.get_device_properties(0).total_memory)
    return S,d
def boot(sc,S,td,h,x):
    t=Teacher6(sc);project=Path(t.cfg['project'])
    sys.path[:0]=[str(project),str(project/'libs')]
    p=td/'base.ply'
    with p.open('wb')as f:f.write(h);x.tofile(f)
    (td/'config.json').write_text(json.dumps(dict(t.cfg,model=str(p))))
    R=S.Renderer(td)
    assert len(R.m._xyz)==len(x) and R.m.active_sh_degree==3 and len(t.views)==15
    assert base.sha(R.m._semantic.detach().cpu().numpy())==base.sha(x[:,61:93])
    p.unlink()
    train,held=split(t,R)
    assert not set(train)&set(held) and set(plan[sc]['train'])<=set(train)
    old=[int(r['view'])for r in base.read_csv(V9/f'render/{sc}/trust_rgb.csv')]
    assert held==old
    return t,R,train,held
def get_params(m):
    return (m._xyz,m._scaling,m._rotation,m._features_dc,m._opacity,m._features_rest)
def loadp(x,p):
    a,b,c,d,e,f=p
    for v,y in zip(p,[x[:,:3],x[:,55:57],x[:,57:61],x[:,None,6:9],x[:,54:55],x[:,9:54].reshape(len(x),3,15).transpose(0,2,1)]):
        v.copy_(torch.from_numpy(np.ascontiguousarray(y)))
def matrix(x,m):
    y=x.copy()
    a,b,c,d,e,f=[z.detach().cpu().numpy()for z in get_params(m)]
    y[:,:3]=a;y[:,55:57]=b;y[:,57:61]=c;y[:,6:9]=d[:,0];y[:,54:55]=e
    y[:,9:54]=f.transpose(0,2,1).reshape(len(y),-1)
    y[:,61:93]=m._semantic.detach().cpu().numpy()
    return y
def gt(R,i):
    with Image.open(R.c['workspace']/'images_undistorted'/R.v[i][0])as im:
        y=torch.from_numpy(np.array(im.convert('RGB'),dtype='u1')).permute(2,0,1).contiguous()
    return y.cuda().float().div_(255.)
def direction(z,target):
    a=z.norm(dim=0)
    b=target.norm(dim=0)
    c=(z*target).sum(0)/(a.clamp_min(1.e-6)*b.clamp_min(1.e-6))
    return .025*((a.detach()>1.e-6)*(b>1.e-6)*a.detach()*(1.-c)).mean()
def step(opt,p,s,n,j,measure):
    dot=lambda x,y:(x*y).sum(1,keepdim=True)
    g=p.grad;st=opt.state[p]
    m=st['exp_avg']/(1.-.9**(n+1))
    D=1./((st['exp_avg_sq']/(1.-.999**(n+1))).sqrt()+1.e-10)
    z=D*s;r=D*m
    k=(torch.minimum(dot(g,z),dot(m,z))/dot(s,z).clamp_min(1.e-30)).clamp(0.,1.)
    k=torch.minimum(k,(dot(r,r)/dot(z,z).clamp_min(1.e-30)).sqrt())
    d=k*z
    p.add_(d,alpha=-opt.param_groups[j]['lr'])
    if measure:
        active=(dot(g,g)>0)&(dot(s,s)>0)
        used=active&(k>0)
        adverse=(dot(g,d)<-1.e-6*dot(g,r).abs())|(dot(m,d)<-1.e-6*dot(m,r))|(dot(s,d)<0)
        return torch.stack([x.float().sum()for x in (active,used,used&adverse,dot(d,d),dot(r,r))])
def order_of(train,total,offset):
    rng=np.random.default_rng(24)
    n=total+offset
    return sum([rng.permutation(train).tolist()for _ in range((n+len(train)-1)//len(train))],[])[offset:n]
def run(sc,S,td,which,steps):
    prefix=which=='warm'
    keys=['warm']if prefix else which.split(',')
    keys=[k for k in keys if not (STORE/sc/(k+'.json')).exists()]
    if not keys:return
    h,x=base.restore(sc,'rgb')if prefix else restore(sc,'warm')
    t,R,train,held=boot(sc,S,td,h,x)
    from utils.training import _ssim,create_window
    import non_diff_mechanism
    assert 'interactive/corrected'in non_diff_mechanism._C.__file__
    if not prefix:R.render=overlay()
    m=R.m;params=get_params(m)
    centers=torch.stack([R.camera(i).camera_center for i in t.views])
    radius=float((centers-centers.mean(0)).norm(dim=1).max())*1.1
    gtimgs={v:gt(R,v)for v in train}
    cameras={v:R.camera(v)for v in train}
    shapes=set(tuple(a.shape[1:])for a in gtimgs.values())
    zeros={shape:torch.zeros((32,*shape),device='cuda')for shape in shapes}
    window=create_window(11,3).cuda()
    offset=240 if prefix else 1440
    order=order_of(train,steps,offset)
    assert set(order)==set(train)
    visible=list(plan[sc]['train'])
    print('ready',sc,len(x),len(train),held,'radius',radius,'shape',sorted(shapes),flush=True)
    for key in keys:
        grids={}
        with torch.no_grad():
            loadp(x,params)
            for index,p in enumerate(params):
                p.grad=None;p.requires_grad_(prefix or index<5)
        if key not in ('warm','rgb'):
            f=field(sc,key,len(x))
            m._semantic=torch.from_numpy(f).cuda()
            with np.load(V9/f'models/general9/local/{sc}_{key}.npz')as basis:
                for v in visible:
                    z=representation(key,sc,v,basis)[0]
                    grids[v]=F.interpolate(z[None].cuda(),size=gtimgs[v].shape[1:],mode='bilinear',align_corners=False)[0].contiguous()
        else:m._semantic=torch.from_numpy(x[:,61:93].copy()).cuda()
        locked=base.sha(m._semantic.detach().cpu().numpy())
        assert not m._semantic.requires_grad
        torch.cuda.reset_peak_memory_stats()
        rates=[3.2e-6*radius,8.e-4,2.e-4,.00125,.005,.0000625] if prefix else [1.6e-6*radius,5.e-4,1.e-4,.000625,.0025]
        opt=torch.optim.Adam([dict(params=[q],lr=rate)for q,rate in zip(params,rates)],eps=1.e-10,fused=True)
        start=time.monotonic();diag=[];seen=set();tr=[]
        for n,v in enumerate(order):
            ratio=.1+.9*math.cos(.5*math.pi*n/steps)**2
            for group,rate in zip(opt.param_groups,rates):group['lr']=rate*ratio
            opt.zero_grad(set_to_none=True)
            target=gtimgs[v];c=cameras[v];c._semantic_cuda_cache=grids.get(v,zeros[tuple(target.shape[1:])])
            out=R.render(c,m,R.pipe,R.bg)
            c._semantic_cuda_cache=None
            y=out['render'];err=y-target
            loss=.8*(err.square()+(4./255)**2).sqrt().mean()+.2*(1-_ssim(y,target,window,11,3))
            if v in grids:
                sem=direction(out['frozen_render'],grids[v])
                gs=torch.autograd.grad(sem,params[:3],retain_graph=True)
            loss.backward()
            opt.step()
            if v in grids:
                with torch.no_grad():
                    measure=v not in seen
                    for j,(p,s)in enumerate(zip(params,gs)):
                        a=step(opt,p,s,n,j,measure)
                        if measure:diag.append(a)
                    seen.add(v)
                del gs,sem
            if n==0 or (n+1)%200==0:
                tr.append(dict(scene=sc,method=key,step=n+1,view=v,train_loss=float(loss.detach()),seconds=time.monotonic()-start))
                print(sc,key,n+1,round(tr[-1]['train_loss'],6),'seconds',round(tr[-1]['seconds'],2),'MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
            del loss,out,y,err
        torch.cuda.synchronize();duration=time.monotonic()-start
        summary=[0.]*5 if not diag else torch.stack(diag).sum(0).cpu().tolist()
        assert (not grids)or(len(seen)==15 and len(diag)==45 and summary[1]>0)
        assert base.sha(m._semantic.cpu().numpy())==locked and not m._semantic.requires_grad
        y=matrix(x,m)
        assert np.isfinite(y).all()
        if not prefix:assert np.array_equal(y[:,9:54],x[:,9:54])
        meta=dict(steps=steps,offset=offset,rates=rates,train=train,held=held,semantic=sorted(seen),semantic_steps=sum(v in grids for v in order),
                  order_sha=base.sha(np.array(order,dtype='<i4')),seconds=duration,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  reserved_mib=torch.cuda.max_memory_reserved()/2**20,active=summary[0],used=summary[1],adverse=summary[2],d_norm2=summary[3],rgb_norm2=summary[4])
        folder=ROOT/'render'/sc;folder.mkdir(exist_ok=True,parents=True)
        base.write_csv(folder/f'{key}_train.csv',tr)
        record=pack(sc,key,h,y,x,meta)
        print(sc,key,'packed',record['bytes'],'frozen',record['feature_sha'],flush=True)
        del opt,grids,y
        torch.cuda.empty_cache()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--methods',default='warm')
    a.add_argument('--scenes',required=True)
    a.add_argument('--steps',type=int,default=1200)
    args=a.parse_args()
    assert args.methods=='warm'or set(args.methods.split(','))<=set(ARMS)
    S,driver=device()
    for sc in args.scenes.split(','):
        with tempfile.TemporaryDirectory(dir=TMP)as d:run(sc,S,Path(d),args.methods,args.steps)
        gc.collect();torch.cuda.empty_cache()
