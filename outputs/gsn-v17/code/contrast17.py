"""An address-conditioned firing budget removes common scene activation."""
from fit17 import *
def center(p,x,m):
    # Conditional KL projection. Solve separately for each sending population.
    prod=(p*(1-p))@m
    lo=x.min(dim=1,keepdim=True).values
    hi=x.max(dim=1,keepdim=True).values
    for i in range(18):
        b=(lo+hi)/2
        a=p/(p+(1-p)*(b-x).exp())
        diff=((a-p)@m)[:,None]
        hi=torch.where(diff>0,hi,b)
        lo=torch.where(diff>0,b,lo)
    return a-p
def train2(sc,t):
    key=job(sc,t);path=R/f'contrast/{key}.npz'
    pkg=np.load(X/f'compact/spread/{key}.npz');c=pkg['codes'];w=pkg['gain']
    meta1=meta(Z/'train/checks'/key)
    assert sha(c)==meta1['address']
    p=gpu(w.reshape(K,K))/255;m=gpu(np.bincount(c,minlength=K));m[0]=0
    weights=meta(R/'stage'/key)['weights']
    obs=readviews(sc,t,p,m);move,purity,coeff,n0=fitm(p,m,obs)
    del obs
    moved=(p+move).clamp(0,1)
    # Residual log-odds shrinkage by own marginal variance. Quantized deterministic
    # contacts have zero tangent space and cannot be changed by the projection.
    active=(p>0)&(p<1)
    def logit(x):return torch.logit(x,eps=.5/255)
    innovation=(logit(moved)-logit(p))*active
    # Remove view-common responses before asking the receiving population for consensus.
    contrast=center(p,innovation,m)
    delta=center(p,logit(moved)*active,m)
    h=norm(p*m.sqrt());r=norm(p.T*m.sqrt())
    sim=((h@h.T)*(r@r.T)).clamp(0,1).sqrt()
    # Agreement of independent receptive fields with camera-specific corrections.
    corr=contrast.clamp_min(0)*sim+contrast.clamp_max(0)*(1-sim)
    moderated=delta.clamp_min(0)*sim+delta.clamp_max(0)*(1-sim)
    def syn(d):return ((p+d).clamp(0,1)*255).round().byte().cpu().numpy()
    def signed(d):
        v=2*weights[1]*.75*(sharpen((p+d).clamp(0,1))-sharpen(p))
        return (v*32).round().clamp(-127,127).to(torch.int8).cpu().numpy()
    output=dict(budget=syn(contrast),margin=syn(corr),firing=signed(contrast),adaptive=signed(corr),focus=syn(delta),local=signed(moderated))
    for v in output.values():assert (v[0]==0).all() and (v[:,0]==0).all()
    rec=dict(scene=sc,teacher=t,codes=sha(c),W=sha(w),constraint_error=float(torch.max((contrast@m).abs())/m.sum()),**{k:sha(v)for k,v in output.items()})
    (Z/f'train/contrast/{key}.json').write_text(json.dumps(rec))
    with path.with_suffix('.tmp').open('wb')as h:np.savez_compressed(h,**output)
    path.with_suffix('.tmp').replace(path)
    print(key,rec['constraint_error'],torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(1300*2**20/torch.cuda.get_device_properties(0).total_memory)
    (R/'contrast').mkdir(exist_ok=True,parents=True);(Z/'train/contrast').mkdir(exist_ok=True)
    jobs=[(s,t)for t in ['dinov3','radio','sam1','sam2']for s in SCENES]
    with torch.inference_mode():
        while jobs:
            for s,t in jobs.copy():
                if not (PULSE/f'out/{job(s,t)}.npz').exists():continue
                if not (R/f'contrast/{job(s,t)}.npz').exists():train2(s,t)
                jobs.remove((s,t))
            time.sleep(1)
