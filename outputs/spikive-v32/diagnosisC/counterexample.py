"""Equal field energy, unequal support and distance. A deterministic mathematical check."""
import numpy as np
x,y=np.indices((64,64))
r=np.maximum(abs(x-32),abs(y-32))
for size,amp in [(1,1.),(4,1.),(4,.5)]:
    a=np.zeros_like(r,dtype='f8')
    a[r==size]=amp
    a[32,32]=0.
    energy=a*a
    tag=(size,amp,int((a>0).sum()))
    print('radius in cells, amplitude, count',tag,'log-rms',round(.5*np.log(energy.mean()),8),
          'log-rms of squared response',round(.5*np.log((energy**2).mean()),8))
    if tag==(1,1.,8):base=.5*np.log(energy.mean())
    if tag==(4,.5,32):assert .5*np.log(energy.mean())==base
# The first two energy summaries cannot distinguish equal responses translated to a distant ring.
near=np.zeros_like(r,dtype='f8');far=near.copy()
near[(r==1)]=1.
at=np.flatnonzero(r.ravel()==8)[::8]
far.ravel()[at]=1.
assert near.sum()==far.sum()==8 and (near**4).sum()==(far**4).sum()
print('Equal 8-cell energies at one vs eight cells of distance')

