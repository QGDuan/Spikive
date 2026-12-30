"""Bounded, query-parallel V5 joint propagation. One reusable object per graph."""
from __future__ import annotations
from pathlib import Path
import ctypes as ct
import functools
import itertools
import operator
import subprocess
import tempfile
import threading
import numpy as np

TRACE=('waves','second','first_n','delayed','blocked','checked','effective_views','first_admitted',
       'delayed_1','delayed_more','first_waves','different_relay')
FEATURES=('log_count_ratio','inverse_sqrt_count_delta','trust_gap_local','trust_gap_relay')

@functools.lru_cache(None)
def _kernel():
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'batch5.so'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','-fopenmp',
                        str(Path(__file__).with_suffix('.cpp')),'-o',str(path)],check=True)
        f=ct.CDLL(str(path)).batch5
        p=ct.c_void_p
        f.argtypes=[p,p,ct.c_char_p,p,p,p,p,ct.c_int,ct.c_int,p,p,p,p,p]
        f.restype=ct.c_int
        return f

class Batch5:
    """Share an initialized Pulse5's immutable graph, tokens, trust and policy.

    .clicks(seeds) returns a list of (ids, wave_ends, edge_reads) in input order.
    .trace() returns the corresponding trace dictionaries, as in Pulse5.trace().
    .chunks(seeds) yields (predictions, traces) in bounded batches for streams.
    The memory bound covers native scratch, reusable output slots and copied
    numeric result arrays per call. Existing model data and Python containers
    belong to the caller. Set threads explicitly for a smaller budget.
    """
    def __init__(self,pulse,threads=4,memory_mib=384):
        from route5 import FEATURES as live
        if tuple(live)!=FEATURES:raise ValueError('unexpected Router feature schema')
        self.p=pulse
        self.threads=t=operator.index(threads)
        if t<1 or t>128:raise ValueError('threads must be in 1..128')
        self.n=n=int(pulse.n)
        if not 0<n<=1<<20:raise ValueError('invalid graph count')
        self.memory=budget=operator.index(memory_mib)*(1<<20)
        if budget<=0:raise ValueError('memory_mib must be positive')
        self.w=np.ascontiguousarray(np.r_[pulse.router.w,pulse.router.b],dtype=np.float64)
        if self.w.shape!=(5,) or not np.isfinite(self.w).all():raise ValueError('invalid route')
        g,r,table,model,trust=pulse.graph,pulse.remote,pulse.buf,pulse.model,pulse.trust
        if not all(a.flags.c_contiguous for a in [g,r,model,trust]):
            raise ValueError('Batch5 expects contiguous read-only model inputs')
        if (g.dtype!=np.uint32 or r.dtype!=np.uint32 or int(g[0])!=n or int(r[0])!=n or
                model.shape!=(3,n) or model.dtype!=np.uint8 or trust.dtype!=np.uint8 or
                trust.shape!=(n,) or not isinstance(table,bytes)):
            raise ValueError('invalid V5 array layout')
        self._keep=(g,r,table,model,trust)
        self._head=(g.ctypes.data,r.ctypes.data,table,model.ctypes.data,trust.ctypes.data,self.w.ctypes.data)
        # One Cell (24 bytes) + local IDs and wave ends per neuron per worker.
        # Relay writes directly into reusable output slots, not a third array.
        self.private_bytes=(32*n+64)*t
        row=8*n+128
        self.capacity=cap=min(128,(budget-self.private_bytes)//(row+8*n))
        if cap<1:raise MemoryError('increase memory_mib or reduce threads')
        self._cells=np.zeros((t,n,6),dtype='u4')
        self._local=np.empty((t,2,n),dtype='u4')
        self._counter=np.zeros((t,16),dtype='u4')
        self._out=np.empty((cap,2,n),dtype='i4')
        self._info=np.empty((cap,16),dtype='u8')
        self._tail=tuple(a.ctypes.data for a in (self._cells,self._local,self._counter,self._out,self._info))
        self.workspace=self.private_bytes+cap*row
        self.output_limit=budget-self.workspace
        self._lock=threading.Lock()
        self._call=_kernel()
        self._trace=[]
        self.used=0;self.fallback=0
    def _invoke(self,values,remaining):
        raw=np.asarray(values)
        if raw.ndim!=1 or raw.dtype.kind not in 'iu':raise TypeError('integer seed vector required')
        if int(raw.min())< -1 or int(raw.max())>=self.n:raise IndexError('seed outside graph')
        seeds=np.ascontiguousarray(raw,dtype='i4')
        m=len(seeds)
        if not 0<m<=self.capacity:raise ValueError('bad chunk length')
        used=self._call(*self._head,seeds.ctypes.data,m,self.threads,*self._tail)
        if used<=0:raise RuntimeError(f'native batch error {used}')
        self.used=max(self.used,int(used))
        batch=[];traces=[]
        for i in range(m):
            info=self._info[i]
            if info[14]:
                self.fallback+=1
                y=self.p.click(int(seeds[i]),'joint')
                trace=self.p.trace()
                remaining-=y[0].nbytes+y[1].nbytes
            else:
                n,k=int(info[12]),int(info[0])
                if not 0<=k<=n<=self.n:raise RuntimeError('native size error')
                remaining-=4*(n+k)
                if remaining<0:raise MemoryError('output exceeds budget, use .chunks(seeds)')
                y=self._out[i,0,:n].copy(),self._out[i,1,:k].copy(),int(info[13])
                trace=dict(zip(TRACE,map(int,info[:12]))) if k else {}
            if remaining<0:raise MemoryError('output exceeds budget, use .chunks(seeds)')
            batch.append(y);traces.append(trace)
        return batch,traces,remaining
    def clicks(self,seeds):
        """Materialize results for a finite batch. Use chunks() for long iterators."""
        with self._lock:
            self._trace=[];self.used=0;self.fallback=0
            results=[];traces=[];remaining=self.output_limit
            it=iter(seeds)
            while True:
                block=list(itertools.islice(it,self.capacity))
                if not block:break
                if len(results)+len(block)>self.output_limit//2048:
                    raise MemoryError('too many rows, use .chunks(seeds)')
                values,stats,remaining=self._invoke(block,remaining)
                results.extend(values);traces.extend(stats)
            self._trace=traces
            return results
    def trace(self):
        with self._lock:return [x.copy() for x in self._trace]
    def chunks(self,seeds):
        it=iter(seeds)
        while True:
            block=list(itertools.islice(it,self.capacity))
            if not block:return
            with self._lock:
                self.used=0;self.fallback=0
                values,stats,_=self._invoke(block,self.output_limit)
                self._trace=stats
            yield values,[z.copy() for z in stats]
