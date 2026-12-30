"""Same V6 start, identical train order, real FHGS/CUDA, frozen teacher.
source code/render9_env.sh
"$py" -Bu code/render9_train.py --modes orig,conditional --scenes horse
Outputs V9 render/{scene}/. Scratch checkpoints in TMP only for later packaging.
"""
import argparse,gc,hashlib,os,sys,time,tempfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from multi8 import edge_f1
from ff8 import boot,device,parameters,invariant,KEYS
from fhgs8 import capture
from grid7 import plan,TMP,V6
from render6_apply import digest
from render6_train import split
from refine8 import representation
from table6 import read,write
import export8
ROOT=Path(__file__).resolve().parents[1]
V8=ROOT.parent/'gsn-split'
DST=Path(os.environ.get('RENDER9_RUN',ROOT/'render'))
TEACHERS=('sam1','sam2','dinov3','radio')
assert TMP==Path('/dev/shm/gsn9/render')
def localgrid(sc,name):
    proof=next(r for r in read(ROOT/'metrics/render9_local.csv')if r['scene']==sc and r['teacher']==name)
    key=sc+'_'+name
    src=ROOT/f'models/general9/local/{key}.npz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==proof['basis']
    f=np.load(TMP/f'local/{key}.npy')
    assert digest(f)==proof['sha']
    with np.load(src,allow_pickle=False)as basis:
        maps={v:representation(name,sc,v,basis)[0]for v in plan[sc]['train']}
    return torch.from_numpy(f).cuda(),maps

def tmpgrid(sc,name):
    proof={row['scene']:row for row in read(V8/f'metrics/fields_{name}.csv')}[sc]
    stamp=TMP/'grids'/name/sc/'READY'
    for _ in range(600):
        if stamp.exists():break
        time.sleep(1)
    assert stamp.is_file(),stamp
    # Reuse only immutable V8 feature columns, never the V8 trained geometry.
    h,x=export8.restore(sc,name)
    f=x[:,61:93].copy()
    assert digest(f)==proof['sha']
    del x
    with np.load(V8/f'models/{name}_projection.npz',allow_pickle=False)as basis:
        maps={v:representation(name,sc,v,basis)[0]for v in plan[sc]['train']}
    return torch.from_numpy(f).cuda(),maps

def correction(grad,aux):
    sq=grad.square().sum(1,keepdim=True)
    z=aux-grad*((grad*aux).sum(1,keepdim=True).clamp_max(0)/sq.clamp_min(1.e-30))
    return z*(sq/z.square().sum(1,keepdim=True).clamp_min(1.e-30)).clamp_max(1.).sqrt()

def nextadam(opt,p,x,n):
    # Bias-corrected step at the *same* current Adam state, before multiplying by -lr.
    st=opt.state.get(p,{});m=st.get('exp_avg',0.);q=st.get('exp_avg_sq',0.)
    return (.9*m+.1*x)/(1-.9**(n+1))/(((.999*q+.001*x.square())/(1-.999**(n+1))).sqrt()+1.e-10)

def check_grads(opt,p,aux,z,n):
    g=p.grad
    delta=nextadam(opt,p,g+z,n)-nextadam(opt,p,g,n)
    def dot(a,b):return (a*b).sum(1)
    l=dot(g,g)
    active=(l>0)&(dot(aux,aux)>0)
    post=dot(delta,g)
    return torch.stack([v.float().sum()for v in (
        active,active&(dot(g,aux)<0),active&(dot(g,z)< -1.e-6*l),active&(post<0),
        dot(aux,aux),l,dot(z,z),(-post).clamp_min(0),post.clamp_min(0),
        l*(dot(g,aux)<0),l*(post<0)
    )])
GRAD=('active','oppose','project_oppose','adam_oppose','sem_norm2','rgb_norm2','aux_norm2','adam_bad','adam_good','rgb_opposed','rgb_adam_bad')

def check_maps(out):
    a=out['rend_alpha']
    f=out['rend_fgt_dist']
    c=out['rend_fcf_dist']
    d=f/a.clamp_min(1.e-6)
    return torch.stack([x.sum()for x in (a,f,c,a*(d>=1.98),a*(d<=.02),a*d*(2.-d),a*(a<.5),f*(a<.5))])
PIX=('alpha','fgt','fcf','saturated','zero','variance','low_alpha','low_fgt')

def semantic_loss(out,conditional):
    a=out['rend_alpha']
    f=out['rend_fgt_dist']
    c=out['rend_fcf_dist']
    if not conditional:return .025*(f.mean()+c.mean())
    # Keep the same forward scale and a bounded derivative. Condition on
    # *hit*, instead of also rewarding a low hit probability.
    normalized=a.detach()/a.clamp_min(1.e-6)
    return .025*((normalized*f).mean()+(normalized.square()*c).mean())

def direction_loss(out):
    # J=stopgrad(||Z||) (1-cos(Z,t)), valid directions only.
    # Its dJ/dZ is bounded and orthogonal to Z, independent of common mass.
    Z=out['frozen_render']
    t=out['semantic']
    m=Z.norm(dim=0)
    n=t.norm(dim=0)
    valid=(m.detach()>1.e-6)&(n>1.e-6)
    c=(Z*t).sum(0)/(m.clamp_min(1.e-6)*n.clamp_min(1.e-6))
    return .025*(valid*m.detach()*(1.-c)).mean()

def align_step(opt,group,p,s,n,measure):
    # The Adam moments contain RGB gradients only. Conditional on its realized
    # diagonal metric D, the candidate d=k Ds must satisfy g.d,m.d >= k^2 s.Ds.
    # Its Euclidean norm may not exceed that of the RGB step either.
    def dot(a,b):return (a*b).sum(1,keepdim=True)
    st=opt.state[p]
    g=p.grad
    m=st['exp_avg']/(1-.9**(n+1))
    D=1./((st['exp_avg_sq']/(1-.999**(n+1))).sqrt()+1.e-10)
    z=D*s
    base=D*m
    sg,sm=dot(g,z),dot(m,z)
    k=(torch.minimum(sg,sm)/dot(s,z).clamp_min(1.e-30)).clamp(0.,1.)
    k=torch.minimum(k,(dot(base,base)/dot(z,z).clamp_min(1.e-30)).sqrt())
    d=z*k
    p.add_(d,alpha=-group['lr'])
    if measure:
        active=(dot(g,g)>0)&(dot(s,s)>0)
        a=active&(k>0)
        bad=(dot(g,d)<-1.e-6*dot(g,base).abs())|(dot(m,d)<-1.e-6*dot(m,base))|(dot(s,d)<0)
        return torch.stack([v.float().sum()for v in (active,a,a&bad,sg<0,sm<0,dot(d,d),dot(base,base),k,dot(g,d),dot(m,d),dot(s,d))])
TRUST=('active','accepted','opposed','g_negative','m_negative','step_norm2','base_norm2','total_k','photo_gain','moment_gain','semantic_gain')

def atomic_rows(dest,rows):
    tmp=dest.with_suffix('.part')
    write(tmp,rows)
    tmp.replace(dest)

def schedule(train,steps):
    rng=np.random.default_rng(24)
    return sum([rng.permutation(train).tolist()for _ in range((steps+len(train)-1)//len(train))],[])[:steps]

def run(sc,S,td,args):
    t,R=boot(sc,td,S)
    from utils.training import ssim
    import non_diff_mechanism
    assert 'interactive/corrected' in non_diff_mechanism._C.__file__
    local=not set(args.modes)&{'orig','conditional'}
    if local:
        from render9_backend import overlay
        R.render=overlay()
    train,held=split(t,R)
    assert not set(train)&set(held) and set(plan[sc]['train'])<=set(train) and set(plan[sc]['test'])<=set(held)
    m=R.m;params=parameters(m);sh=m._features_rest
    with np.load(V6/f'render/consensus/{sc}.npz')as z,torch.no_grad():
        delta=torch.from_numpy(z['delta'].astype('f4')).cuda()
        params[-1].add_(delta[:,:1]);sh[:,:3].add_(delta[:,1:4])
    original=tuple(x.detach().clone()for x in params)
    prf_orig=digest(np.concatenate([p.cpu().numpy().ravel()for p in original]))
    orig_feature=m._semantic
    centers=torch.stack([R.camera(i).camera_center for i in t.views])
    radius=float((centers-centers.mean(0)).norm(dim=1).max())*1.1
    R.cam.clear()
    folder=DST/sc;folder.mkdir(parents=True,exist_ok=True)
    steps=args.steps
    order=schedule(train,steps);order_sha=digest(np.array(order,dtype='<i4'))
    assert set(order)==set(train)
    old={r['method']:r for r in read(V8/'metrics/multi8_views.csv')if r['scene']==sc}
    if steps==240:assert old['rgb']['seed_order']==order_sha
    cpu={}
    def view(v,grids):
        assert not R.cam
        if v not in cpu:
            with Image.open(R.c['workspace']/'images_undistorted'/R.v[v][0])as im:
                cpu[v]=torch.from_numpy(np.array(im.convert('RGB'),dtype='u1')).permute(2,0,1).contiguous()
        img=cpu[v].cuda().float().div_(255.)
        c=R.camera(v)
        g=grids.get(v)
        c._semantic_cuda_cache=(torch.zeros((32,*img.shape[1:]),device='cuda') if g is None else F.interpolate(g.cuda()[None],size=img.shape[1:],mode='bilinear',align_corners=False)[0].contiguous())
        try:out=R.render(c,m,R.pipe,R.bg)
        finally:c._semantic_cuda_cache=None;R.cam.clear()
        return img,out
    for name in args.teachers:
        if all((folder/(mode+'_'+name+'.csv')).exists()for mode in args.modes):continue
        if name=='rgb':m._semantic=orig_feature;grids={}
        else:m._semantic,grids=(localgrid if local else tmpgrid)(sc,name)
        locked=invariant(m)
        if not local or name=='rgb':assert locked['_semantic']==old[name]['feature_sha']
        for mode in args.modes:
            if name=='rgb'and mode in ['conditional','direction','rawlocal']:continue
            aligned=mode=='trust'
            arm=mode+'_'+name;dest=folder/(arm+'.csv')
            if dest.exists():continue
            torch.cuda.reset_peak_memory_stats();start=time.monotonic()
            with torch.no_grad():
                for p,x in zip(params,original):p.copy_(x);p.grad=None;p.requires_grad_(True)
            rates=[1.6e-6*radius,5.e-4,1.e-4,.00025]
            opt=torch.optim.Adam([dict(params=[p],lr=lr)for p,lr in zip(params,rates)],eps=1.e-10,foreach=False)
            diag=[];measured=set()
            for n,v in enumerate(order):
                for group,lr in zip(opt.param_groups,rates):group['lr']=lr*(.1+.9*np.cos(np.pi*.5*n/steps)**2)
                opt.zero_grad(set_to_none=True)
                img,out=view(v,grids)
                y=out['render']
                rgb=.8*((y-img).square()+(8./255)**2).sqrt().mean()+.2*(1-ssim(y,img))
                if v in grids:
                    sem=direction_loss(out)if aligned or mode=='direction'else semantic_loss(out,mode=='conditional')
                    gs=torch.autograd.grad(sem,params[:3],retain_graph=True)
                rgb.backward()
                if aligned:opt.step()
                if v in grids:
                    with torch.no_grad():
                        measure=v not in measured
                        if measure:maps=check_maps(out)
                        for tag,p,g,group in zip(KEYS,params,gs,opt.param_groups):
                            if aligned:dvals=align_step(opt,group,p,g,n,measure)
                            else:
                                z=correction(p.grad,g)
                                if measure:dvals=check_grads(opt,p,g,z,n)
                                p.grad.add_(z)
                                del z
                            if measure:diag.append((n,v,tag,torch.cat([dvals,maps])))
                        if measure:measured.add(v)
                    del gs,sem,g
                if not aligned:opt.step()
                del out,y,img,rgb
            del opt
            torch.cuda.synchronize()
            assert locked==invariant(m) and not m._semantic.requires_grad
            if diag:
                rows=[dict(scene=sc,method=arm,step=n,view=v,param=tag,**dict(zip((TRUST if aligned else GRAD)+PIX,d.cpu().tolist())))for n,v,tag,d in diag]
                assert len(rows)==45
                atomic_rows(folder/(arm+'_stats.csv'),rows)
            with torch.no_grad():
                if args.cache:
                    outdir=TMP/'results'/arm;outdir.mkdir(parents=True,exist_ok=True)
                    np.savez(outdir/f'{sc}.npz',**{k:p.detach().cpu().numpy()for k,p in zip(KEYS,params)})
                rows=[]
                for v in held:
                    img,out=view(v,{})
                    y=out['render'].clamp(0,1);alpha=out['rend_alpha'];mask=(alpha>=.5).float().squeeze()
                    low,high=mask.chunk(2,dim=0)
                    rows.append(dict(scene=sc,method=arm,view=v,click=int(v in plan[sc]['test']),train=len(train),test=len(held),steps=steps,
                        psnr=float(-10*torch.log10((y-img).square().mean())),ssim=float(ssim(y,img)),mae=float((y-img).abs().mean()),coverage=float(mask.mean()),
                        upper=float(low.mean()),lower=float(high.mean()),edge_f1=edge_f1(y,img),alpha_sha=digest(alpha.cpu().numpy()),feature_sha=locked['_semantic'],
                        start=prf_orig,seed_order=order_sha,peak_mb=round(torch.cuda.max_memory_allocated()/2**20,1),
                        reserved_mb=round(torch.cuda.max_memory_reserved()/2**20,1),free_mb=round(torch.cuda.mem_get_info()[0]/2**20,1)))
                    if v in plan[sc]['test'] and args.pictures:capture(y,folder/f'{arm}_{v}.png')
                    del out,img,y,mask,alpha,low,high
            atomic_rows(dest,rows)
            print(sc,arm,len(rows),'dB',round(np.mean([r['psnr']for r in rows]),5),'s',round(time.monotonic()-start,2),'MiB',rows[-1]['peak_mb'],flush=True)
            torch.cuda.empty_cache()
        del grids

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--teachers',type=lambda s:s.split(','),default=['rgb',*TEACHERS])
    cli.add_argument('--modes',type=lambda s:s.split(','),default=['orig'])
    cli.add_argument('--steps',type=int,default=240)
    cli.add_argument('--scenes',type=lambda s:s.split(','),default=list(plan))
    cli.add_argument('--pictures',action='store_true')
    cli.add_argument('--cache',action='store_true')
    args=cli.parse_args()
    assert (set(args.modes)<={'orig','conditional'}or set(args.modes)<={'rawlocal','direction','trust'}) and set(args.teachers)<={'rgb',*TEACHERS}
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    S,driver=device()
    for sc in args.scenes:
        with tempfile.TemporaryDirectory(dir=TMP)as td:run(sc,S,Path(td),args)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
