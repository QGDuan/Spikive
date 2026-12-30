"""Alternative split solving integrated transmittance error without any image or semantic target.
Run on exactly the same frozen X15 parents, directions and scales as impulse15.
"""
import math, torch
from train15 import *
import impulse15 as ref
def constants():
    # Integrals of products divided by pi. S = G1 + G2, C = G1*G2, P = parent at unit peak.
    k,d=.8,.6
    ps=4*k/math.sqrt(2*(1+k*k))*math.exp(-d*d/(2*(1+k*k)))
    pc=2*k/math.sqrt(3*(2+k*k))*math.exp(-(d/k)**2)
    ss=2*k*(1+math.exp(-(d/k)**2))
    sc=4*k/3*math.exp(-4/3*(d/k)**2)
    cc=k/2*math.exp(-2*(d/k)**2)
    return ps,pc,ss,sc,cc
def fit(a):
    ps,pc,ss,sc,cc=constants()
    lo,hi=torch.zeros_like(a),torch.ones_like(a)
    # The derivative of half the quadratic error is monotone on [0,1].
    assert sc>2*cc and ss-6*sc+6*cc>0
    for _ in range(28):
        b=(lo+hi)*.5
        err=-a*ps+b*(ss+2*a*pc)+b*b*(-3*sc+2*b*cc)
        lo,hi=torch.where(err<0,b,lo),torch.where(err<0,hi,b)
    return (lo+hi)*.5
def squared(a,b):
    ps,pc,ss,sc,cc=constants()
    return a*a-2*a*b*ps+b*b*(ss+2*a*pc-2*b*sc+b*b*cc)
def validate():
    # Independent quadrature for four very different optical depths.
    x=torch.linspace(-7,7,561,dtype=torch.float64)
    p=torch.exp(-.5*(x[:,None]**2+x[None,:]**2))
    l=torch.exp(-.5*(((x[:,None]-.6)/.8)**2+x[None,:]**2));r=l.flip(0)
    for a in [.05,.33,.67,.99]:
        b=fit(torch.tensor(a,dtype=torch.float64)).item()
        def numerical(t):return ((a*p-(t*(l+r)-t*t*l*r))**2).sum().item()*.025**2/math.pi
        assert abs(numerical(b)-squared(a,b))<1e-12
        assert numerical(b)<min(numerical(b-1e-4),numerical(b+1e-4)) and b<1
        print('quadrature',a,b,numerical(b))
if __name__=='__main__':
    validate()
    if '--check' in sys.argv:sys.exit(0)
    dst=Z/'optical_fit';dst.mkdir(exist_ok=True)
    def policy(a,mass):
        b=fit(a)
        assert torch.all(squared(a,b)<=squared(a,mass)+1e-6)
        return b,dict(l2_mass=float(squared(a,mass).mean()),l2_fit=float(squared(a,b).mean()))
    driver=setup_device();torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(2600*2**20/torch.cuda.get_device_properties(0).total_memory)
    while True:
        wanted=[(s,t)for s in SCENES for t in FIELDS if not (dst/f'{s}_{t}_optical.csv').is_file()]
        if not wanted:break
        for sc in SCENES:
            tasks=[t for s,t in wanted if s==sc and (ref.dst/f'{s}_{t}_optical.csv').is_file()]
            if tasks:
                d=prepare(sc)
                for t in tasks:ref.one(sc,t,d,dst,policy);gc.collect();torch.cuda.empty_cache()
                del d
        time.sleep(6)
