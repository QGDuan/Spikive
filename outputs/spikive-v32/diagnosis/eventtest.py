"""Pure CPU cross-check for event32.so. No training data, test points or fitted labels."""
from pathlib import Path
import ctypes as ct
from collections import defaultdict
import numpy as np
T=Path(__file__).resolve().parent
solve=ct.CDLL(str(T.parent/'code/event32.so')).solve32
solve.argtypes=3*[ct.c_int]+4*[ct.c_void_p]+3*[ct.c_float]+6*[ct.c_void_p]
solve.restype=ct.c_int
def reference(seed,D,W,B,A,G,rho,launch):
    # All eligible sender contributions, no B+G early pruning.
    n=len(D)
    full=[seed];ticks=[0];need=[0];spiked=np.zeros(n,bool);spiked[seed]=True
    sources=[seed];incoming=defaultdict(list)
    t=0
    while sources:
        t+=1
        batch=dict()
        for i in sources:
            for h,w in zip(D[i],W[i]):
                if spiked[h] or w<=0 or A[i]<=0:continue
                batch[h]=batch.get(h,0.)+float(A[i])*float(w)
        sources=[]
        for h,charge in batch.items():
            incoming[h].append((charge,t))
            m=sum(c*rho**(t-before)for c,before in incoming[h])
            b=float(B[h])+(launch if t==1 else 0.)
            if b+G*m/(1.+m)>=0:
                sources.append(h);full.append(h);ticks.append(t)
                need.append(b+G*charge/(1.+charge)<0)
                spiked[h]=True
    return np.array(full),np.array(ticks),np.array(need)
def test(seed,D,W,B,A,G,rho,launch):
    n=len(D)
    ids=np.empty(n,'i4');tick=np.empty(n,'i4');needs=np.empty(n,'u1')
    stats=np.zeros(2,'i4');seen=np.zeros(n,'u1');blocked=np.zeros(n,'u1')
    def ptr(x):
        assert x.flags.c_contiguous
        return x.ctypes.data
    p=solve(n,16,seed,*map(ptr,(D,W,B,A)),G,rho,launch,*map(ptr,(ids,tick,needs,stats,seen,blocked)))
    ref=reference(seed,D,W,B,A,G,rho,launch)
    for actual,v in zip([ids[:p],tick[:p],needs[:p]],ref):
        assert np.array_equal(actual,v)
    return p,int(needs[:p].sum()),int(blocked.sum())
if __name__=='__main__':
    rng=np.random.default_rng(3291)
    rows=[]
    for i in range(225):
        n=97
        D=np.argsort(rng.uniform(size=(n,n))+2*np.eye(n),axis=1)[:,:16].astype('i4')
        W=rng.uniform(0,1,size=D.shape).astype('f4')
        B=rng.uniform(-2,.1,n).astype('f4');A=rng.uniform(0,1,n).astype('f4')
        rho=float([.0,.85,1][i%3])
        launch=float([-.9,-.25,0,.5,1.5][i//3%5]);G=float([0,1.,2.5][i//15%3])
        rows.append(test(0,D,W,B,A,G,rho,launch))
    print('PASS',len(rows),'ordered random graph trials (5 launch x 3 rho x 3 gain x 5 streams)')
    print('Total spikes, memory-dependent spikes and permanently blocked rows:',np.sum(rows,0))

