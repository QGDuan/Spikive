"""Stress test actual model, compact workspace, wraparound, duplicates and Python ties."""
import argparse,os
if __name__=='__main__':
    os.environ.update(OMP_WAIT_POLICY='PASSIVE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if hasattr(os,'sched_getaffinity'):
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from batch5 import Batch5
from batch5_bench import prompts,sequence
from batch5_source import load_pulse

def check(arm='v5',scene='horse'):
    p=load_pulse(arm,scene)
    s=prompts(arm,scene)[1]
    rng=np.random.default_rng(751)
    seeds=[0,-1,p.n-1,s[0],s[0],-1,*s,*rng.integers(0,p.n,64).tolist()]
    expected=[];traces=[]
    for i in seeds:
        expected.append(p.click(i,'joint'));traces.append(p.trace())
    assert any(v.get('second')==1 for v in traces) and any(v.get('second')==0 for v in traces)
    digest=sequence(expected)
    try:Batch5(p,threads=3,memory_mib=1)
    except MemoryError:pass
    else:raise AssertionError('failed to enforce memory limit')
    for t in (1,3,6):
        budget=max(1,(p.n*(32*t+64)+(1<<20))>>20)
        b=Batch5(p,t,budget)
        assert b.capacity<len(seeds)
        b._counter[:,0]=0xfffffffe
        pairs=list(b.chunks(iter(seeds)))
        assert sequence([x for ys,_ in pairs for x in ys])==digest
        assert [q for _,qs in pairs for q in qs]==traces
        # Stress the numerical guard, without mutating the original frozen router.
        weights=b.w.copy()
        b.w.fill(0)
        y=b.clicks(seeds[:b.capacity])
        assert sequence(y)==sequence(expected[:b.capacity])
        assert b.fallback==sum(i>=0 for i in seeds[:b.capacity])
        b.w[:]=weights
        prev=y[0][0].copy()
        b.clicks(seeds[b.capacity:2*b.capacity])
        assert np.array_equal(y[0][0],prev)
        print(f'capacity {b.capacity}, private {b.private_bytes/(1<<20):.2f} MiB, {t}T, {len(seeds)} prompts OK')
    b=Batch5(p,threads=3,memory_mib=256)
    with ThreadPoolExecutor(max_workers=2)as pool:
        left,right=pool.map(b.clicks,[seeds,seeds[::-1]])
    assert sequence(left)==sequence(right[::-1])==digest
    print('concurrent caller test and independent arrays OK')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('arm');ap.add_argument('scene')
    a=ap.parse_args();check(a.arm,a.scene)
