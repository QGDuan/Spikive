"""Frozen-view joint synapse learning. No evaluation data or semantic heads.
x is incoming mass from OTHER addresses divided by 1+mass, as in the membrane.
All coefficients are estimated together; ablations freeze terms only at inference.
"""
from learn import *
import torch.nn.functional as F
def fit(sc,t):
    ts=time.monotonic()
    tag=job(sc,t); d=N/f'metrics/fit/{tag}.json'; audit=meta(d)
    profile=meta(R/f'stage/{tag}')
    g=profile['weights']; unit=1.5*g[1]
    with np.load(X/f'compact/spread/{tag}.npz')as h: z=h['codes']; base=h['gain'].reshape(K,K)
    oldB=np.load(A/f'bias/models/{tag}.npz')['bias17'].reshape(K,K)
    oldC=np.load(A/f'models/{tag}.npz')['confirm'].reshape(K,K)
    assert sha(oldB)==audit['previousB'] and sha(oldC)==meta(A/f'train/agree/{tag}')['confirm']
    assert sha(z)==audit['address'] and sha(base)==audit['previousW']
    p=cuda(base)/255;m=cuda(np.bincount(z,minlength=K));m[0]=0
    info=meta(N/f'train/checks/{tag}')
    _,cloud=ply(LIVE/sc/(t+'.ply'))
    feat=cloud[:len(z),61:93].copy()
    adj=np.fromfile(R/f'stage/{sc}.adj','<u4').reshape(-1,12)
    assert sha(feat)==profile['feature'] and sha(adj)==profile['adj'] and adj.max()<len(z)
    # E[j,k] = # physical incoming neighbors in other groups per family in j.
    jj=z.astype('i4')[:,None]*K+z[adj]
    e=cuda(np.bincount(jj.ravel(),minlength=K*K).reshape(K,K))
    e.fill_diagonal_(0);e[:,0]=0;e[0]=0;e/=m[:,None].clamp_min(1)
    # Deterministic prototypes. Inner product of the means gives E[cos(seed,receiver)].
    f=feat.astype('d')
    f/=np.linalg.norm(f,axis=1,keepdims=True).clip(1e-12)
    avg=cuda(np.stack([np.bincount(z,weights=col,minlength=K)for col in f.T],1))/m[:,None].clamp_min(1)
    avg[0]=0
    cs=(avg@avg.T).clamp(-1,1)
    # Accumulate the complete weighted normal equations, including x*1, x*cs.
    n,s,sx,sxx,sxy=[torch.zeros_like(p)for i in range(5)]
    src=RAM/f'pulse/out/{tag}.npz'
    assert sha(src.read_bytes())==audit['confidence']
    with np.load(src)as h:
        for i in range(15):
            obs=h['a'+str(i)]
            assert sha(obs)==info['train'][i]['response']
            a=cuda(obs)/255;mass=cuda(h['m'+str(i)]);score=cuda(h['s'+str(i)])
            match=((p*mass)@a).square()/((p.square()@mass)[:,None]*(a.square().T@mass)[None,:]).clamp_min(1e-9)
            y=a.square()*score;att=y*match
            hit=((att/att.sum(1,keepdim=True).clamp_min(1e-12))@a.T).clamp(0,1)
            vis=(mass/m.clamp_min(1)).clamp(0,1).sqrt()
            strength=(att.sum(1)/y.sum(1).clamp_min(1e-9)).clamp(0,1).sqrt()
            measure=(vis*strength)[:,None]*vis[None,:]
            measure.fill_diagonal_(0);measure[:,0]=0;measure[0]=0
            # h_ij itself is not added to incoming mass. A training proxy, not a rollout.
            contact=(hit*vis)@e.T
            x=contact/(1+contact)
            n+=measure;s+=measure*hit;sx+=measure*x;sxy+=measure*x*hit;sxx+=measure*x*x
    ok=(p>0)&(p<1)&(n>0)
    proj,_,_=calibrate(p,m,n,s)
    # Target = projected mean residual + within-view innovation.
    # Thus the expected contact budget is fixed without declaring hidden pairs negative.
    sy=n*(proj-p)
    sxy+=sx*(proj-p-s/n.clamp_min(1.e-10))
    # Prior: one neutral unit per free coefficient. Normalize sender mass per receiver.
    weight=m[:,None]*ok
    weight=weight/weight.sum(0).clamp_min(1)
    out={}; stats={}
    def encode(name,a):
        out[name]=array(a.round().clamp(-128,127).to(torch.int8))
    def solve(label,allow_feature=True,conditional=False):
        # Schur complement of diag(1+sum r*x^2). Exact joint ridge optimum.
        a=1+sxx
        h=n-sx*sx/a;rhs=sy-sx*sxy/a
        if conditional:
            b=rhs/(1+h);c=torch.zeros_like(m)
        else:
            r=cs if allow_feature else 0*cs
            aa=1+(weight*h).sum(0);bb=(weight*h*r).sum(0);dd=1+(weight*h*r*r).sum(0)
            u=(weight*rhs).sum(0);v=(weight*rhs*r).sum(0)
            det=aa*dd-bb*bb
            b=(dd*u-bb*v)/det
            c=(aa*v-bb*u)/det
        z0=b+c*cs
        w=(sxy-sx*z0)/a*ok
        loss=lambda w,t:(weight*(sxx*w*w+2*sx*w*t+n*t*t-2*sxy*w-2*sy*t)).sum()
        risk=loss(w,z0)+(weight*w*w).sum()+((weight*b*b).sum() if conditional else b.square().sum()+c.square().sum())
        assert torch.isfinite(w).all() and risk<=1.e-5
        eq=weight*(sx*w+n*z0-sy)
        err0=(w*a+sx*z0-sxy)[ok].abs().max()
        err1=(b+sx*w+n*z0-sy)[ok].abs().max() if conditional else (eq.sum(0)+b).abs().max()
        err2=(c+(eq*cs).sum(0)).abs().max() if allow_feature else torch.zeros_like(err1)
        assert max(err0,err1,err2)<5.e-5
        # Use the same slope for the propagation weight and the saturating gain.
        syn=torch.where(ok,p+w,p)
        out[label+'W']=array((syn*255).round().clamp(0,255).byte())
        encode(label+'gain',cuda(oldC)+32*unit*w)
        encode(label+'bias',cuda(oldB)+32*unit*b*ok)
        if allow_feature:
            out['jfeature']=array((c*unit).float())
            out['jreceiver']=array((b*unit).float())
            encode('neuronbias',torch.ones_like(p)*32*unit*b)
            out['neuronbias'][0,:]=0
            out['stopmask']=array(ok.byte())
        stats[label]=dict(risk_delta=float(risk),mean_abs_slope=float(w[ok].abs().mean()),
                 max_kkt=float(max(err0,err1,err2)),abs_bias=float(b.abs().mean()),
                 mean_abs_modulation=float(c.abs().mean()),cross_term=float((weight*(2*sx*w*z0)).sum()),
                 npositive=int((w>0).sum()),nnegative=int((w<0).sum()))
    solve('j');solve('a',False);solve('p',False,True)
    for k,val in out.items():
        assert np.isfinite(val).all()
        if val.ndim==2:assert not val[0].any() and not val[:,0].any(),k
        val.tofile(D/f'fit/{tag}.{k}')
        audit['files'][k]=sha(val)
        if k.endswith(('W','bias','gain')):
            prev=oldC if k.endswith('gain')else oldB if k.endswith('bias')else base
            audit['changes'][k]=[int((val>prev).sum()),int((val<prev).sum())]
    audit['joint']=dict(stats=stats,weights=g,adj=sha(adj),source_feature=sha(feat),oldC=sha(oldC),
                          seconds=time.monotonic()-ts,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    d.with_suffix('.partial').write_text(json.dumps(audit,indent=1));d.with_suffix('.partial').replace(d)
    print(tag,stats['j'],round(audit['joint']['seconds'],2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(3.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    with torch.inference_mode():
        for t in FIELDS:
            for sc in SCENES:fit(sc,t)

