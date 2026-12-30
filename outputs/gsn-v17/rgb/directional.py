"""V17. Conditional appearance at fixed topology. No evaluation imagery in fitting."""
from train16 import *
import zstandard as zstd
import torch.nn.functional as F
import inspect
from utils.training import _ssim
WORK=Path(__file__).resolve().parent
PREV=WORK.parents[1]/'gsn-v16'
C0=.28209479177387814
C1=.4886025119029199
# Use exactly FHGS' SSIM window and padding, prior to spatial averaging.
func=inspect.getsource(_ssim)
assert func.count('return ssim_map.mean()')==1
exec(func.replace('def _ssim(', 'def structural(').replace('return ssim_map.mean()', 'return ssim_map'))

def session():
    driver=setup_device()
    torch.set_num_interop_threads(1);torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(8500*2**20/torch.cuda.get_device_properties(0).total_memory)
    return driver

def load_views(sc,holdout=False):
    root,inputs,train,held,teachers,photos=cameras(sc)
    assert not set(held)&set(train)
    cam={};gt={};zeros={}
    chosen=held if holdout else train
    for i in chosen:
        v=inputs[i]
        with Image.open(root/'images_undistorted'/v[0]) as im: a=np.array(im.convert('RGB'),dtype='u1')
        assert sha(a)==photos[i]['sha']
        gt[i]=torch.tensor(a,device='cuda').permute(2,0,1).contiguous().float().div_(255)
        cam[i]=mkcam(root,v)
        hw=tuple(a.shape[:2])
        if hw not in zeros:zeros[hw]=torch.zeros((32,*hw),device='cuda')
        cam[i]._semantic_cpu=cam[i]._semantic_cuda_cache=zeros[hw]
    return SimpleNamespace(cam=cam,gt=gt,train=[] if holdout else train,held=held if holdout else [],
        window=create_window(11,3).cuda(),bg=torch.zeros(3,device='cuda'),pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False))

def source(sc,t):
    src=R.parent/f'ply/{sc}/{t}.ply'
    m=from_ply(src,3);h,x=ply(src);ref=meta(src)
    old=PREV/'joint/models'/job(sc,t)
    z=zstd.ZstdDecompressor().decompress(old.with_suffix('.zst').read_bytes())
    delta=np.frombuffer(z,'u1').reshape(3,4,len(x)).transpose(2,0,1).copy().view('<u4')[:,:,0]
    dc=(x[:,6:9].view('<u4')+delta).view('f4')
    assert sha(dc)==meta(old)['dc_sha'] and ref['ply_sha']==meta(old)['source']
    m._features_dc[:,0].copy_(torch.tensor(dc,device='cuda'))
    assert not any(v.requires_grad for v in [m._semantic,m._xyz,m._features_dc,m._features_rest,m._snn_sh_weights,m._snn_thresholds])
    return m,h,x,ref

def direction(d,m,v):
    delta=m._xyz-d.cam[v].camera_center
    return delta/delta.norm(dim=1,keepdim=True).clamp_min(1e-8)

def product(x,y):
    return x[:,:,None]*y[:,None,:]

def inv3(a):
    c0,c1,c2=a.unbind(1)
    b0=torch.linalg.cross(c1,c2);b1=torch.linalg.cross(c2,c0);b2=torch.linalg.cross(c0,c1)
    det=(c0*b0).sum(1)
    return torch.stack([b0,b1,b2],dim=2)/det[:,None,None].clamp_min(1e-14)

def mv(a,x):
    return (a*x[:,None,:]).sum(2)
def vm(x,a):
    return (a*x[:,:,None]).sum(1)

def regression(m,d):
    # z_v is the per-Gaussian RGB error observed through *actual* alpha compositing.
    # For each Gaussian, solve for an intercept and a slope on the centred sphere.
    # Weight is visible projected mass. One typical view of shrinkage per slope:
    # lambda_i = sum_v (m_iv / M_i)^2. Intercept is unpenalized.
    assert not d.held and set(d.train)==set(d.gt)==set(d.cam)
    X=m._xyz
    mass=torch.zeros_like(X[:,:1]);m2=mass.clone();s1=torch.zeros_like(X);e1=s1.clone()
    s2=torch.zeros((len(X),3,3),device=X.device);se=s2.clone()
    obs={}
    for v in d.train:
        u=direction(d,m,v)
        with torch.no_grad():y=rgb(d,m,v).clamp_(0,1);err=d.gt[v]-y
        num=adjoint(d,m,v,err)
        den=adjoint(d,m,v,torch.ones_like(err))[:,:1].contiguous()
        mass+=den;m2+=den.square();s1+=den*u;e1+=num
        s2+=product(den*u,u);se+=product(u,num)
        obs[v]=den,num,y
    mass=mass.clamp_min(1e-10)
    mu=s1/mass;dc=e1/mass
    cov=s2/mass[:,:,None]-product(mu,mu)
    cross=se/mass[:,:,None]-product(mu,dc)
    ridge=(m2/mass.square()).clamp(1./len(d.train),1.)
    inv=inv3(cov+ridge[:,:,None]*torch.eye(3,device=X.device))
    B=inv@cross
    return SimpleNamespace(obs=obs,mass=mass,mu=mu,dc=dc,inv=inv,B=B)

def predictions(m,d,fit,v):
    # Sherman-Morrison removal of this view from the local normal equations.
    # The shrinkage depends only on geometry and visibility, never on RGB.
    den,num,y=fit.obs[v];q=direction(d,m,v)-fit.mu
    w=den/fit.mass;z=num/den.clamp_min(1e-10)
    h=w*(1+(mv(fit.inv,q)*q).sum(1,keepdim=True))
    c=(fit.dc-w*z)/(1-w).clamp_min(1e-5)
    joint=(fit.dc+vm(q,fit.B)-h*z)/(1-h).clamp_min(1e-5)
    fixed=(1-h).clamp(0.,1.)
    # A one-view observation has no predictive support; the formulas above
    # multiply by 1-h before rendering, removing high-leverage extrapolations.
    return rgb(d,m,v,(fixed*c).contiguous()),rgb(d,m,v,(fixed*(joint-c)).contiguous()),h

def gains(d,m,v,y,u,b):
    r=d.gt[v]-y
    cc=(u*u).sum(0);bb=(b*b).sum(0);cb=(u*b).sum(0)
    rc=(r*u).sum(0);rb=(r*b).sum(0)
    g=adjoint(d,m,v,torch.stack([cc,bb,cb]))
    p=adjoint(d,m,v,torch.stack([rc,rb,r.square().sum(0)]))
    return g,p

def solve(g,p):
    # Empirical shrinkage to the common two-dimensional least-squares solution.
    # Exact minimization on [0,1]^2 including all faces.
    a,b,c=g.unbind(1);u,v=p[:,:2].unbind(1)
    det=(a*b-c*c).clamp_min(1e-20)
    x=(u*b-v*c)/det;y=(v*a-u*c)/det
    z=torch.zeros_like(a);o=torch.ones_like(a)
    xx=torch.stack([x,z,o,u/a.clamp_min(1e-15),(u-c)/a.clamp_min(1e-15)]).clamp(0,1)
    yy=torch.stack([y,v/b.clamp_min(1e-15),(v-c)/b.clamp_min(1e-15),z,o]).clamp(0,1)
    E=a*xx.square()+b*yy.square()+2*c*xx*yy-2*u*xx-2*v*yy
    j=E.argmin(0,keepdim=True)
    return torch.cat([xx.gather(0,j),yy.gather(0,j)],0).T

def calibrate(m,d,fit):
    G=torch.zeros_like(m._xyz);P=G.clone();lev=G[:,:1].clone()
    diag=[]
    for v in d.train:
        y=fit.obs[v][2]
        with torch.no_grad():
            u,b,h=predictions(m,d,fit,v)
            lev+=h*fit.obs[v][0]/fit.mass
            err=d.gt[v]-y
            diag.append(torch.stack([err.square().mean(),(err-u).square().mean(),(err-u-b).square().mean(),(err-b).square().mean()]))
        g,p=gains(d,m,v,y,u,b);G+=g;P+=p
    center=solve(G.mean(0,keepdim=True),P.mean(0,keepdim=True))
    lam=G[:,:2].mean(0,keepdim=True)
    G[:,:2]+=lam;P[:,:2]+=lam*center
    w=solve(G,P)*(1-lev).clamp(0,1)
    avg=-10*torch.log10(torch.stack(diag)).mean(0)
    return w,dict(center=center.tolist(),avg=w.mean(0).tolist(),mean_leverage=lev.mean().item(),loo_db=avg.tolist())

def appearance(fit,w):
    B=fit.B*w[:,1,None,None]
    dc=fit.dc*w[:,:1]-vm(fit.mu,B)
    return dc/C0,torch.stack([-B[:,1],B[:,2],-B[:,0]],dim=1)/C1

def structural_weight(m,d,fit,dc,sh):
    a=m._features_dc[:,0].clone();b=m._features_rest[:,:3].clone()
    m._features_dc[:,0].add_(dc);m._features_rest[:,:3].add_(sh)
    S=torch.zeros_like(m._xyz)
    ab=[]
    for v in d.train:
        y=fit.obs[v][2];gt=d.gt[v]
        with torch.no_grad():
            z=rgb(d,m,v).clamp_(0,1)
            s0=structural(y,gt,d.window,11,3);s1=structural(z,gt,d.window,11,3)
            g=(s1-s0).mean(0)
            ab.append(torch.stack([-10*torch.log10((z-gt).square().mean()),s0.mean(),s1.mean()]))
        S+=adjoint(d,m,v,torch.stack([g,g.abs(),torch.ones_like(g)]))
    m._features_dc[:,0].copy_(a);m._features_rest[:,:3].copy_(b)
    wt=(S[:,0:1]/S[:,1:2].clamp_min(1e-14)).clamp(0,1)
    return wt,dict(weight=wt.mean().item(),train_proposal=torch.stack(ab).mean(0).tolist())

if __name__=='__main__':
    driver=session()
    for sc in sys.argv[1:]:
        d=load_views(sc)
        m,*_=source(sc,'sam1');s=time.monotonic()
        f=regression(m,d);w,stats=calibrate(m,d,f)
        dc,sh=appearance(f,w)
        a,st=structural_weight(m,d,f,dc,sh)
        print(sc,stats,st,round(time.monotonic()-s,2),torch.cuda.max_memory_reserved()//2**20,flush=True)
        del d,m,f,w,a,dc,sh;gc.collect();torch.cuda.empty_cache()
