"""CPU stress tests for packed posterior, bounded streams, and ambiguous routes."""
import os
if __name__=='__main__':
    os.environ.update(OMP_WAIT_POLICY='PASSIVE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
import argparse,gc
import numpy as np
from scalebatch import ScaleBatch5,load_aligned,reference_click
from scalebatch_bench import digest,prompts,peak
from scalebatch_posterior import posterior

def check(sc):
    p,s=load_aligned(sc)
    seeds=prompts('v5',sc)[1]
    rng=np.random.default_rng(401)
    tested=0
    for repeat in range(32):
        probe=rng.integers(0,p.n,128)
        z=posterior(s,probe)
        for j,k in enumerate(probe):
            orig=s.posterior(int(k))
            for col in range(3):
                if not np.array_equal(orig[col],z[col][j]):
                    raise RuntimeError((sc,repeat,j,k,col,orig[col],z[col][j]))
        tested+=len(probe)
    print(sc,'posteriors exact',tested,flush=True)
    budget=(p.n*(52*4+12*4)>>20)+1
    b=ScaleBatch5(p,s,threads=4,memory_mib=budget)
    first=next(x for x in seeds if x>=0)
    t=[*seeds,0,p.n-1,first,first,-1,-1]
    ref=[];info=[]
    for a in t:
        ref.append(reference_click(p,s,a));info.append(s.trace())
    for case in [[-1],[-1,-1],[first],[-1,first,-1],t]:
        y=digest([reference_click(p,s,a)for a in case])
        chunks=list(b.chunks(case))
        assert digest([v for z,info0 in chunks for v in z])==y
        if len(case)==len(t):
            assert [v for z,info0 in chunks for v in info0]==info
        assert digest(b.clicks(case))==y
    w=b._w.copy()
    b._w.fill(0.)
    case=t[:b.capacity]
    y=b.clicks(case)
    assert digest(y)==digest(ref[:b.capacity])
    assert b.fallback==sum(seed>=0 for seed in case)
    b._w[:]=w
    print(sc,'capacity',b.capacity,'stress',len(t),'OK, RSS peak',round(peak(),1),'MiB',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('scenes',nargs='+')
    for sc in ap.parse_args().scenes:
        check(sc);gc.collect()
