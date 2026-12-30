"""Training-only parallel kernels. Time only probe propagation and vote counts.
Check all counts against episode.cpp, both final graph and training proxy.
"""
from stage5 import SCENES,OUT
from batch5_source import load_pulse
import os,tempfile,subprocess,time,math,csv,random,sys
from pathlib import Path
import numpy as np
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from perf5 import save
def compile_both(d):
    ref=[]
    for a in ['episode','episode_omp']:
        p=Path(d)/f'{a}.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-fopenmp',str(OUT/f'code/{a}.cpp'),'-o',str(p)],check=True)
        lib=ct.CDLL(str(p))
        func=lib.episodes if a=='episode' else lib.episodes_omp
        v=ct.c_void_p;u=ct.c_uint32;extra=[] if not ref else [ct.c_int]
        func.argtypes=[v,ct.c_char_p,v,u,u,v,v]+extra
        func.restype=ct.c_int if ref else None
        ref.append(func)
    return ref
def test(sc,compiled,runs=9):
    p=load_pulse('v5',sc,archive=True).d
    N=int(p.n);graph=p.graph
    rng=np.random.default_rng(19519)
    seed=rng.choice(N,128,replace=False).astype('u4')
    rngorder=random.Random(641);case={}
    def invoke(g,probes,H,S,budget,t):
        args=[g.ctypes.data,p.buf,probes.ctypes.data,len(probes),budget,H.ctypes.data,S.ctypes.data]
        if not t:compiled[0](*args)
        else:
            used=compiled[1](*args,t)
            assert used==min(t,len(probes)),(used,t)
    counts=[0,1,2,4,8]
    rows=[]
    # A real final FHGS state and the training graph built on the same state.
    from online import contacts
    from archive5 import dest,rebuild
    import torch, zipfile
    with zipfile.ZipFile(dest('v5',sc)) as z:
        raw=rebuild(z);m=np.frombuffer(raw,'<f4',offset=raw.index(b'end_header\n')+11).reshape(N,110)
        names=[line.split()[-1]for line in raw[:raw.index(b'end_header\n')].decode().splitlines() if line.startswith('property float')]
        xyz=torch.from_numpy(m[:,:3].copy())
        f=torch.from_numpy(m[:,[names.index(f'semantic_{i}') for i in range(32)]].copy())
    # Use CPU only to build the proxy, outside timed sections.
    proxy=contacts(xyz,f,0)
    del m,f,xyz,raw
    H=np.zeros((N,42),'f4');S=np.zeros(8,'u8')
    for kind,g in [('proxy',proxy),('final',graph)]:
        H.fill(0);S.fill(0)
        invoke(g,seed,H,S,8192,0)
        target,stats=H.copy(),S.copy()
        assert H.sum()==sum(S[5:7])
        clocks={t:[]for t in counts}
        for i in range(runs+1):
            order=counts.copy();rngorder.shuffle(order)
            for t in order:
                H.fill(0);S.fill(0)
                start=time.perf_counter_ns();invoke(g,seed,H,S,8192,t)
                dt=(time.perf_counter_ns()-start)/1e6
                assert np.array_equal(target,H) and np.array_equal(stats,S),(kind,t)
                if i:clocks[t].append(dt)
        med={k:np.median(v) for k,v in clocks.items()}
        for t in counts:
            rows.append(dict(scene=sc,graph=kind,gs=N,edges=int(g[1]),probes=len(seed),budget=8192,votes=int(S[5]+S[6]),repeats=runs,
                     mode='omp' if t else 'serial',threads=t or 1,ms=med[t],speedup=med[0]/med[t],vs_omp1=med[1]/med[t],exact=True))
        print(sc,kind,'serial 1 2 4 8',*[round(med[t],2) for t in counts],flush=True)
    # Repeated sources, short budgets, partial teams, non-empty histories.
    for size,cap in [(1,1),(7,3),(83,65),(158,8192)]:
        qs=np.resize(seed,size)
        H.fill(.125);S.fill(1);invoke(proxy,qs,H,S,cap,0)
        target,stats=H.copy(),S.copy()
        for t in [1,4,8]:
            H.fill(.125);S.fill(1);invoke(proxy,qs,H,S,cap,t)
            assert np.array_equal(H,target) and np.array_equal(stats,S)
    return rows
if __name__=='__main__':
    import torch
    torch.set_num_threads(3)
    scenes=SCENES if sys.argv[1:]==['all'] else sys.argv[1:] or ['horse']
    with tempfile.TemporaryDirectory() as d:
        libs=compile_both(d)
        rows=[]
        for sc in scenes:rows+=test(sc,libs)
        save(OUT/'metrics/episodes5.csv',rows)
        if scenes==SCENES:
            result=[]
            for k in ('proxy','final'):
                subset=[r for r in rows if r['graph']==k]
                for i in range(5):
                    z=subset[i::5];assert len(z)==8
                    value=sum(r['ms'] for r in z)
                    result.append(dict(graph=k,scenes=len(z),mode=z[0]['mode'],threads=z[0]['threads'],ms=value,
                          speedup=sum(r['ms']for r in subset[::5])/value,vs_omp1=sum(r['ms']for r in subset[1::5])/value))
            save(OUT/'metrics/episodes5_aggregate.csv',result)
