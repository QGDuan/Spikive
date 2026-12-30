"""A screened Dirichlet problem with contacts fitted to the same model.
The solution only estimates evidence. IDs come from the causal spike queue."""
from fit17 import *
def fit(sc,t):
    key=job(sc,t);path=R/f'screen/{key}.npz'
    pkg=np.load(X/f'compact/spread/{key}.npz');c=pkg['codes'];w=pkg['gain']
    ref=meta(Z/'train/checks'/key)
    assert sha(c)==ref['address']
    p=gpu(w.reshape(K,K))/255;m=gpu(np.bincount(c,minlength=K));m[0]=0
    weights=meta(R/'stage'/key)['weights']
    raw=np.load(R/f'contrast/{key}.npz')['budget'];assert sha(raw)==meta(Z/'train/contrast'/key)['budget']
    calibrated=gpu(raw)/255
    # Conductance between populations = mass product times reciprocal affinity.
    # Self links provide a unit step for an isolated address.
    a=p*p.T
    deg=a@m
    P=(a*m)/deg[:,None].clamp_min(1.e-10)
    # H = (D+L)^-1 D, with L=D-A. One unit of local fidelity for one unit of diffusion.
    # Two distinct signals: existing contacts and camera innovations.
    x=torch.cat((p.T,calibrated.T),dim=1)
    lhs=2*torch.eye(K,device='cuda')-P
    sol=torch.linalg.solve(lhs,x)
    err=float((lhs@sol-x).abs().max());assert err<1.e-4
    base,field=sol.T.chunk(2,dim=0)
    def normalize(x):return (x/x.diagonal()[:,None].clamp_min(1.e-8)).clamp(0,1)
    response=normalize(base)
    native=normalize(field)
    def gain(d):
        d=d.clone()
        d.fill_diagonal_(0);d[0]=0;d[:,0]=0
        return (d*32).round().clamp(-127,127).to(torch.int8).cpu().numpy()
    def step(q):
        # First variation of posterior at the existing directed edge, driven by
        # a bipolar field. An observed zero or one cannot be displaced.
        return (p+p*(1-p)*(2*q-1)).clamp(0,1)
    def release(q):return gain(1.5*weights[1]*(sharpen(q)-sharpen(p)))
    def syn(q):return (q*255).round().byte().cpu().numpy()
    def odds(q):
        # Relative contrast of the screened current against the raw seed.
        return torch.logit(q,eps=.5/255)-torch.logit(p,eps=.5/255)
    # A directed estimate does not require the reverse stimulus to be identical.
    def reciprocal(q):return (q*q.T).clamp(0,1).sqrt()
    mutual=reciprocal(native)
    # Equal votes of two elicitation paths, each compared with the sending address itself.
    b=step(mutual)
    output=dict(diffuse=syn(b),flow=release(b),damp=gain(odds(native)),
                excite=gain(odds(response)),signed=gain(odds(mutual)),
                biasfield=release(step(response)))
    rec=dict(scene=sc,teacher=t,codes=sha(c),W=sha(w),input=sha(raw),equation_error=err,**{k:sha(v)for k,v in output.items()})
    (Z/f'train/screen/{key}.json').write_text(json.dumps(rec))
    with path.with_suffix('.tmp').open('wb')as h:np.savez_compressed(h,**output)
    path.with_suffix('.tmp').replace(path)
    print(key,err,torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(1500*2**20/torch.cuda.get_device_properties(0).total_memory)
    (R/'screen').mkdir(exist_ok=True,parents=True);(Z/'train/screen').mkdir(exist_ok=True)
    with torch.inference_mode():
        for t in FIELDS:
            for s in SCENES:
                if not (R/f'screen/{job(s,t)}.npz').exists():fit(s,t)
