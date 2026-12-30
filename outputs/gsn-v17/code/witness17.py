"""Soft consistency of a two-hop witness; all observations are from one teacher."""
from fit17 import *
def bounds(p):
    a=p.clone()
    a.fill_diagonal_(1);a[0]=a[:,0]=0
    low=torch.empty_like(p);high=low.clone();product=low.clone()
    # Inner index is a corroborating address. No iteration to all-pairs closure.
    for block in range(0,len(p),16):
        s=slice(block,block+16)
        x=a[s,:,None]
        low[s]=(x+a).amax(1)-1
        high[s]=1-(x-a).amax(1)
        product[s]=(x*a).amax(1)
    return (low-p).clamp_min(0),(p-high).clamp_min(0),(product-p).clamp_min(0)
def fit(sc,t):
    key=job(sc,t);path=R/f'ranges/{key}.npz'
    pkg=np.load(X/f'compact/spread/{key}.npz');c=pkg['codes'];w=pkg['gain']
    ref=meta(Z/'train/checks'/key)
    assert sha(c)==ref['address']
    p=gpu(w.reshape(K,K))/255;m=gpu(np.bincount(c,minlength=K));m[0]=0
    weights=meta(R/'stage'/key)['weights']
    plus,minus,prod=bounds(p)
    # A probability assigned to the same object under an exchangeable partition
    # would obey these inequalities. Directed multi-scale scores need not.
    d=plus-minus
    def syn(q):
        q=q.clone();q[0]=0;q[:,0]=0;q.diagonal().copy_(p.diagonal())
        return (q.clamp(0,1)*255).round().byte().cpu().numpy()
    def release(mov):
        v=1.5*weights[1]*(sharpen((p+mov).clamp(0,1))-sharpen(p))
        v[0]=0;v[:,0]=0;v.fill_diagonal_(0)
        return (v*32).round().clamp(-127,127).to(torch.int8).cpu().numpy()
    # Measure positive and negative corrections against native responses.
    C,Y,_=readviews(sc,t,p,m);C=C.sum(0);Y=Y.sum(0)
    D=gpu(np.load(R/f'contrast/{key}.npz')['budget'])/255
    def fit_group(target,confidence):
        # Two-column nonnegative box-constrained least squares. Include a pooled row
        # of average weight as a shared shrinkage observation within this teacher.
        weight=confidence*m.sqrt()
        def pool(x):
            u=x.sum(1)
            return u+u.mean()
        M=pool(weight*plus*plus)
        N=pool(weight*minus*minus)
        J=pool(weight*plus*minus)
        A=pool(target*m.sqrt()*plus)
        B=-pool(target*m.sqrt()*minus)
        def div(num,den):return (num/den.clamp_min(1.e-12)).clamp(0,1)
        det=M*N-J*J
        coeff=[(div(A*N+B*J,det),div(B*M+A*J,det))]
        for k in (0.,1.):
            coeff.extend([(torch.full_like(A,k),div(B+k*J,N)),(div(A+k*J,M),torch.full_like(A,k))])
        losses=torch.stack([M*a*a+N*b*b-2*(J*a*b+A*a+B*b)for a,b in coeff])
        ii=losses.argmin(0);ix=torch.arange(K,device='cuda')
        u,v=[torch.stack(x)[ii,ix]for x in zip(*coeff)]
        return plus*u[:,None]-minus*v[:,None],torch.stack((u,v)).cpu().numpy()
    shift,coeff=fit_group(Y-p*C,C)
    balanced,coeff2=fit_group((D-p)*C,C)
    # Only promote with observed conditional evidence, or demote with observed disagreement.
    signal=(Y+p)/(1+C)
    odds=plus*signal-minus*(1-signal)
    focus=plus*D-minus*(1-D)
    # Hard evidence of a cut must survive reversing the query. A one-sided cut may
    # reflect containment (part vs whole). Positive evidence remains directional.
    boundary=torch.minimum(minus,minus.T)
    cut=boundary*(1-D)
    r=plus-cut
    same=plus*signal-cut
    cross=plus-boundary
    output=dict(route=syn(p+r),permit=release(r),agree=syn(p+same),assent=release(same),avoid=syn(p+cross),reverse=release(cross),calibrated=syn(p+shift),correct=release(shift),narrow=syn(p+balanced),tuned=release(balanced),
                gated=syn(p+odds),aware=release(odds),balanced=syn(p+focus),conserve=release(focus),witness=syn(p+d),decide=release(d),extend=release(plus),chain=release(prod-minus),link=syn(p+plus))
    rec=dict(scene=sc,teacher=t,codes=sha(c),W=sha(w),calibration=coeff.tolist(),constrained=coeff2.tolist(),positive=int((plus>0).sum()),negative=int((minus>0).sum()),**{k:sha(v)for k,v in output.items()})
    (Z/f'train/ranges/{key}.json').write_text(json.dumps(rec))
    with path.with_suffix('.tmp').open('wb')as h:np.savez_compressed(h,**output)
    path.with_suffix('.tmp').replace(path)
    print(key,rec['positive'],rec['negative'],torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(1500*2**20/torch.cuda.get_device_properties(0).total_memory)
    (R/'ranges').mkdir(exist_ok=True,parents=True);(Z/'train/ranges').mkdir(exist_ok=True)
    with torch.inference_mode():
        for t in FIELDS:
            for s in SCENES:
                if not (R/f'ranges/{job(s,t)}.npz').exists():fit(s,t)
