"""Vary directional link strength with fixed training data, no changes to LH features."""
from profiles import *
def designs(z):
    w=z.local_w()
    h=np.minimum(z.h,z.hr)
    conf=np.minimum(z.tau,z.rev)
    for name,t in [('solid',.75),('safe',.80),('high',.85)]:
        yield name,np.where(z.links(.7,t),.54,w)
    # Strong evidence in both directions and similar spatial scales
    field=np.load(OUT/'models'/f'{z.sc}_field.npz')
    r=field['r'].ravel()
    scale=r[z.src]/r[z.dst]
    agree=(scale>.65)&(scale<1/.65)
    branches=z.links(.7,.7)
    yield 'scales',np.where(branches&agree,.54,w)
    yield 'shared',np.where(branches&(z.pos>=4)&(z.strong>=.995),.54,w)
    yield 'graded',np.where(branches&agree,np.clip(.36+.21*conf*h,.36,.57),w)
    yield 'degree',np.where(branches&agree,.50,w)
    yield 'narrow',np.where(branches&(h>.90),.54,w)
    yield 'far',np.where(branches&(np.maximum(z.d,z.dr)<1.),.54,w)
if __name__=='__main__':
    for sc in SCENES:
        z=Profiles(sc);print(sc,flush=True)
        for name,w in designs(z):z.write(name,w)
