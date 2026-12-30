"""Calibrate a sender's contact distribution and a receiver intercept from its own 15 views.
No evaluation files, instance masks, names or other teachers are inputs. Stateless by branch.
"""
from pathlib import Path
from data18 import *
import torch, time, argparse
N = Path(__file__).resolve().parents[1]
D = Path('/dev/shm/gsn19')
K = 2048
def cuda(x):
    return torch.as_tensor(x,dtype=torch.float32,device="cuda")
def array(x):
    return x.detach().cpu().numpy()
def fit_evidence(tag,p,m):
    info=meta(N/f'train/checks/{tag}')
    old=meta(Z/f'train/checks/{tag}')
    for k in ('feature','geometry','address','parent','views','xy','peak','train'):
        assert old[k]==info[k],(tag,k)
    assert set(cameras(info['scene'])[4])==set(info['views'])
    cuv=torch.zeros((3,2,K,K),device='cuda')
    with np.load(RAM/f'pulse/out/{tag}.npz') as f:
        for v,check in enumerate(info['train']):
            a=f[f'a{v}']; mass=f[f'm{v}']; conf=f[f's{v}']
            assert sha(a)==check['response'] and sha(mass)==check['mass']
            a=cuda(a)/255.; mass=cuda(mass); conf=cuda(conf)
            # Each view has at most one vote per directed pair, even for repeated SAM prompts.
            # Match responses to the sender profile while restricting comparisons to visible targets.
            match=((p*mass)@a)**2/((p.square()@mass)[:,None]*(a.square().T@mass)[None,:]).clamp_min(1e-9)
            base=a.square()*conf[None,:]
            attention=base*match
            response=(attention/attention.sum(1,keepdim=True).clamp_min(1e-12))@a.T
            vis=(mass/m.clamp_min(1)).clamp(0,1).sqrt()
            strength=(attention.sum(1)/base.sum(1).clamp_min(1e-9)).clamp(0,1).sqrt()
            reliability=(vis*strength)[:,None]*vis[None,:]
            reliability.fill_diagonal_(0)
            reliability[0,:]=0;reliability[:,0]=0
            cuv[v%3,0]+=reliability
            cuv[v%3,1]+=reliability*response.clamp(0,1)
    return cuv,info
def logodds(x):
    return torch.logit(x.clamp(1.e-6,1-1.e-6))
def calibrate(p,m,n,s):
    # One historical pseudo-observation, soft Bernoulli likelihood, exact posterior mean.
    # The row offset is learned by the dual of the minimum-KL projection.
    prior=(p>0)&(p<1)&(n>0)
    mm=m[None,:]*prior
    q=(p+s)/(1+n)
    x=logodds(q)
    target=(p*mm).sum(1)
    lo,hi=torch.full_like(m,-30.),torch.full_like(m,30.)
    for _ in range(26):
        mid=(lo+hi)*.5
        over=(torch.sigmoid(x-mid[:,None])*mm).sum(1)>target
        lo=torch.where(over,mid,lo);hi=torch.where(over,hi,mid)
    projected=torch.where(prior,torch.sigmoid(x-((lo+hi)*.5)[:,None]),p)
    # Residual demand of a receiver, after eliminating the free scale of each stimulus.
    # Family counts weight the sending distribution. Normalize each column to visible camera units.
    real_mass=m[:,None]*prior
    weight=real_mass*n
    unit=real_mass.sum(0).clamp_min(1)
    eff=weight.sum(0)/unit
    def intercept(v):
        y=(weight*v).sum(0)/unit
        return torch.log(y+.5)-torch.log((eff-y).clamp_min(0)+.5)
    b=intercept(projected)-intercept(p)
    return projected,b*prior,q
def train(sc,t):
    tag=job(sc,t)
    ts=time.monotonic()
    src=X/f'compact/spread/{tag}.npz'
    A17=A/f'bias/models/{tag}.npz'
    a0=meta(src);base17=meta(A17)
    with np.load(src)as u,np.load(A17)as h:
        codes=u['codes'];old=u['gain'].reshape(K,K);B=h['bias17'].reshape(K,K)
    assert sha(B)==base17['delta'] and a0['scene']==sc and a0['teacher']==t
    p=cuda(old)/255
    m=cuda(np.bincount(codes,minlength=K));m[0]=0
    stats,info=fit_evidence(tag,p,m)
    assert sha(codes)==info['address'] and sha(old)==meta(A/f'train/models/{tag}')['W']
    h,x=ply(LIVE/sc/(t+'.ply'))
    parent=np.load((LIVE/sc/(t+'.parent.npy')))
    assert sha(parent)==info['parent'] and sha(x[:,61:93])==info['feature']
    assert np.array_equal(parent[:len(codes)],np.arange(len(codes))) and np.array_equal(x[:len(codes),61:93][parent],x[:,61:93])
    assert codes.max()<K and not old[0].any() and not old[:,0].any()
    # Minimize held-out Brier risk over a convex combination. Same teacher and fit views only.
    # The two directional channels are fitted separately against a common starting point.
    allobs=stats.sum(0); num=torch.zeros(3,device=p.device);den=num.clone(); sq=num.clone()
    for i in range(3):
        n,s=stats[i]
        w,b,raw=calibrate(p,m,*(allobs-stats[i]))
        keep=(p>0)&(p<1)
        weight=m[:,None]*m[None,:]*keep
        d=torch.stack((w-p,torch.sigmoid(logodds(p)+b)-p,raw-p))*keep
        num+=(weight*(s-n*p)*d).sum((1,2))
        den+=(weight*n*d.square()).sum((1,2))
        sq+=(weight*(s-n*p).square()/n.clamp_min(1e-10)).sum()
    slope=(num/den.clamp_min(1.e-12)).clamp(0,1)
    proj,b,raw=calibrate(p,m,*allobs)
    reliability=allobs[0]
    w=p+slope[0]*(proj-p)
    adjustment=b*slope[1]
    # Compare activating unsupported contacts separately. No unseen pair receives an update.
    match=(reliability>0)&(p>0)&(p<1)
    bias=cuda(B)
    def encode(a):
        y=torch.round(a*255).clamp(0,255).byte();y.diagonal().copy_(cuda(old).byte().diagonal())
        return array(y)
    def threshold(a):
        return array((bias+torch.round(32*a)).clamp(-128,127).to(torch.int8))
    W=encode(w);B1=threshold(adjustment)
    raw_w=encode(torch.where(match,p+slope[2]*(raw-p),p))
    delta=logodds(w)-logodds(p)
    data=dict(Wfit=W,fitbias=B1,rawFit=raw_w,fullFit=encode(proj),
              signedbias=threshold(b),pairbias=threshold(delta),
              Wfree=encode(p+slope[2]*(raw-p)),Wdec=encode(torch.where(match,torch.sigmoid(logodds(w)-adjustment),p)))
    changes={}
    invisible=array(reliability==0)
    for k,z in data.items():
        prev=B if k.endswith('bias') else old
        assert not z[0].any() and not z[:,0].any() and np.array_equal(prev[invisible],z[invisible])
        changes[k]=[int((z>prev).sum()),int((z<prev).sum())]
    out=D/'fit'/tag
    for k,v in data.items():
        v.tofile(out.with_suffix('.'+k))
    changed=(w-p).abs()
    drift=((w-p)@m).abs().sum()/((p@m).sum())
    assert drift<1.e-5 and torch.isfinite(w).all() and torch.isfinite(b).all()
    rec=dict(scene=sc,teacher=t,feature=info['feature'],address=sha(codes),views=info['views'],parent=info['parent'],
       previousW=sha(old),previousB=sha(B),stats=sha(array(stats)),confidence=sha((RAM/f'pulse/out/{tag}.npz').read_bytes()),
       measured=int((reliability>0).sum()),supported=int(match.sum()),changes=changes,files={k:sha(v)for k,v in data.items()},
       cv=slope.tolist(),brier_gain=((2*slope*num-slope.square()*den)/sq.clamp_min(1e-9)).tolist(),mean_adjust=float(changed.mean()),
       mass_drift=float(drift),peak_MiB=torch.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-ts)
    (N/f'metrics/fit/{tag}.json').write_text(json.dumps(rec,indent=1))
    print(tag,rec['cv'],changes['Wfit'],changes['fitbias'],round(rec['seconds'],3),flush=True)
if __name__=='__main__':
    (N/'metrics/fit').mkdir(exist_ok=True)
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(3.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    with torch.inference_mode():
        for t in ['dinov3','radio','sam1','sam2']:
            for sc in SCENES:
                tag=job(sc,t)
                if (N/f'metrics/fit/{tag}.json').exists(): continue
                begin=time.time()
                while not (RAM/f'pulse/out/{tag}.npz').is_file():
                    if time.time()-begin>600:raise TimeoutError(tag)
                    time.sleep(1)
                train(sc,t)
