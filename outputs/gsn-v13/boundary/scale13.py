"""Match a diffusion radius to the observed effective response volume.
Scale is estimated from the probability of a collision between two
independent draws from a neuron's own response, not a preset radius.
"""
from return13 import *
def diffuse(G,W,mass):
    d=G.sum(1).clamp_min(1.e-9).rsqrt()
    q=(d[:,None]*G*d[None])
    q.diagonal().add_(1.);q*=.5
    def dice(a,b):
        return (2*((a*b)@mass))/(((a*a+b*b)@mass).clamp_min(1e-6))
    prev=[torch.eye(K,device='cuda')]
    kernels=[];tracks=[]
    for _ in range(14):
        affinity(prev,q,3)
        if len(prev)==3:
            a,b,c=prev
            tracks.append(torch.stack((dice(b,W),dice(a,c),b@mass)))
            kernels.append(b)
        q=q@q
    return torch.stack(tracks,0),kernels
def cdf(x,mass):
    idx=torch.argsort(x,stable=True)
    out=torch.empty_like(x)
    out[idx]=(mass[idx].cumsum(0)-mass[idx]*.5)/mass.sum()
    return out
