"""CPU-only query-parallel aligned_scale with a shared, immutable scene.

Every call includes posterior selection, both aligned routes, the additional
scale-conditioned spread and evidence comparison. Never caches prompt outputs.
"""
from __future__ import annotations
import ctypes as ct
import functools,hashlib,itertools,json,operator,subprocess,tempfile,threading,zipfile
from pathlib import Path
import numpy as np
from batch5_source import load_pulse
from batch5 import FEATURES
from route5 import FEATURES as ROUTE_FEATURES
from scale_relative import ScaleRelative
from scalebatch_posterior import posterior
from stage5 import OUT,TMP,path_for,root

@functools.lru_cache(None)
def _native():
    with tempfile.TemporaryDirectory() as td:
        so=Path(td)/'scalebatch.so'
        # Match floating-point compilation of the production spread5 kernel.
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-fPIC','-shared',
                        '-fopenmp','-Wl,-Bsymbolic',str(Path(__file__).with_suffix('.cpp')),
                        '-o',str(so)],check=True)
        fn=ct.CDLL(str(so)).scalebatch5
        p,q,i=ct.c_void_p,ct.c_char_p,ct.c_int
        fn.argtypes=[p,p,q,p,p,p,p,p,p,i,i,i,p,p,p,p,p,p,p]
        fn.restype=i
        return fn

def _sha(data):return hashlib.sha256(data).hexdigest()

def _features(sc,p,archive=False,arm='v5'):
    """Restore only semantic_0 ... semantic_31 from a lossless archive if needed."""
    expected=json.loads((OUT/f'models/graph_{arm}_{sc}.json').read_text())
    n=p.n
    if expected['n']!=n or sc!=expected['scene']:raise ValueError('graph identity mismatch')
    if not archive and (root(arm,sc)/'training.json').is_file():
        path=path_for(arm,sc);source=path/'obs/scene.npz'
        if source.is_file():
            with np.load(source)as z:features=np.ascontiguousarray(z['f'],dtype='f4')
            if _sha(features)!=expected['feature_sha256']:raise ValueError('frozen features mismatch')
            del features
            return ScaleRelative(sc,p.d,path,policy=p.model)
    import zstandard as zstd
    with zipfile.ZipFile(OUT/f'checkpoints/{arm}/{sc}.zip')as z:
        names=[ln.split()[-1] for ln in z.read('header').decode().splitlines() if ln.startswith('property ')]
        if names[61:93]!=[f'semantic_{i}'for i in range(32)]:
            raise ValueError('unexpected semantic columns')
        zz=zstd.ZstdDecompressor()
        if 'feature.zst' in z.namelist():
            data=zz.decompress(z.read('feature.zst'),max_output_size=49*n*4)
            features=np.frombuffer(data,'<f4').reshape(n,49)[:,:32].copy()
        else:
            data=zz.decompress(z.read('columns.zst'),max_output_size=110*n*4)
            b=np.frombuffer(data,'u1').reshape(110,4,n)[61:93]
            features=b.transpose(2,0,1).copy().view('<f4').reshape(n,32)
        if _sha(features)!=expected['feature_sha256']:raise ValueError('archive feature checksum mismatch')
        del data
    TMP.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='scalebatch-',dir=TMP) as td:
        path=Path(td)
        (path/'obs').mkdir()
        np.savez(path/'obs/scene.npz',f=features)
        del features
        return ScaleRelative(sc,p.d,path,policy=p.model)

def load_aligned(sc,*,archive=False,arm='v5',gate='fold'):
    """Isolated Pulse5 + ScaleRelative pair sharing one calibrated M/B table."""
    if arm not in ('clean','v5','uniform','relief','retain'):raise ValueError('invalid calibration')
    p=load_pulse(arm,sc,archive=archive,gate=gate)
    label='' if arm=='v5' else arm+'_'
    f=OUT/f'models/aligned_{label}{sc}.bin'
    meta=json.loads(f.with_suffix('.json').read_text())
    policy=np.fromfile(f,dtype='u1').reshape(3,p.n)
    if (meta['scene']!=sc or meta['n']!=p.n or not meta['exact_geometry'] or
            not meta['exact_features'] or _sha(policy)!=meta['model_sha256'] or
            not np.isin(policy[0],[0,1,3]).all() or
            not np.isin(policy[1:],[0,1,25,40,53,67,80]).all()):
        raise ValueError('invalid or mismatched aligned model')
    # Keep Pulse5's original pointer bindings valid. This is a new instance.
    p.model[:]=policy
    s=_features(sc,p,archive,arm)
    # Populate ScaleRelative's immutable token offsets once per scene.
    _=s.views
    return p,s

def reference_click(p,s,seed):
    return s.click(seed,base=p.click(seed,'joint')[0],direct=False)['relative']

class ScaleBatch5:
    """Independent click scheduling. Inside any one query all wave order is preserved.

    Use from_scene() or pass the pair returned by load_aligned(). A worker count
    smaller than the configured maximum can be selected for each batch. For long
    iterators use chunks(). The memory budget covers the working arrays and
    returned numeric IDs per call, excluding the shared validated model.
    """
    @classmethod
    def from_scene(cls,sc,*,threads=8,memory_mib=704,archive=False,arm='v5',gate='fold'):
        return cls(*load_aligned(sc,archive=archive,arm=arm,gate=gate),threads=threads,memory_mib=memory_mib)
    def __init__(self,pulse,scale,*,threads=8,memory_mib=704):
        self.p=p=pulse;self.scale=s=scale
        self.threads=t=operator.index(threads)
        self.budget=budget=operator.index(memory_mib)*(1<<20)
        if not 1<=t<=8:raise ValueError('threads must be 1..8')
        if not 0<budget<=1024<<20:raise ValueError('memory_mib must be 1..1024')
        self.n=n=int(p.n);self.k=k=int(s.k)
        if not 0<n<=1<<20 or not 1<=k<=32:raise ValueError('graph dimensions')
        if tuple(ROUTE_FEATURES)!=FEATURES or s.d is not p.d or int(s.n)!=n:
            raise ValueError('unaligned scale and base models')
        if not (np.array_equal(s.window,p.model[0])and np.array_equal(s.cut,p.model[2])):
            raise ValueError('scale policy mismatch')
        if p.model.shape!=(3,n) or p.model.dtype!=np.uint8 or p.trust.dtype!=np.uint8 or p.trust.shape!=(n,):
            raise ValueError('invalid model layout')
        if not all(a.flags.c_contiguous for a in [p.graph,p.remote,p.model,p.trust]):
            raise ValueError('non-contiguous arrays')
        self._w=np.ascontiguousarray(np.r_[p.router.w,p.router.b],dtype='f8')
        if self._w.shape!=(5,) or not np.isfinite(self._w).all():raise ValueError('invalid router')
        self._head=(p.graph.ctypes.data,p.remote.ctypes.data,p.buf,p.model.ctypes.data,
                   p.trust.ctypes.data,self._w.ctypes.data)
        # Two independent Cell banks, one reusable list of wave endpoints.
        self.private_bytes=private=t*(52*n+64)
        row=8*n+24*8+56*k+16
        self.capacity=cap=min(128,(budget-private)//(row+4*n))
        if cap<1:raise MemoryError('reduce threads or increase memory_mib')
        self.workspace=private+row*cap
        self.output_limit=budget-self.workspace
        self._joint=np.zeros((t,n,6),'u4')
        self._extra=np.zeros_like(self._joint)
        self._ends=np.empty((t,n),'u4')
        self._stamps=np.zeros((t,16),'u4')
        self._ids=np.empty((cap,2,n),'i4')
        self._meta=np.empty((cap,24),'u8')
        self._counts=np.empty((cap,2,2,k),'f8')
        self._labels=np.empty((cap,k),'u4')
        self._strength=np.empty((cap,k),'f4')
        self._alpha=np.empty((cap,k),'f8')
        self._mass=np.empty((cap,k),'f8')
        self._eff=np.empty((cap,2),'f8')
        self._tail=tuple(a.ctypes.data for a in (self._joint,self._extra,self._ends,self._stamps,
                                                self._ids,self._meta,self._counts))
        self._lock=threading.Lock()
        self._run=_native()
        self._trace=[];self.used=0;self.fallback=0

    def _posterior(self,seeds):
        # Preserve the exact single-query path for one click. For longer
        # batches evaluate each distinct proposal only once per camera.
        valid=np.flatnonzero(seeds>=0)
        if not len(valid):return
        if len(valid)==1:
            label,alpha,mass,_=self.scale.posterior(int(seeds[valid[0]]))
            data=[(label,alpha,mass)]
        else:
            data=zip(*posterior(self.scale,seeds[valid]))
        for i,(label,alpha,mass) in zip(valid,data):
            weight=float(alpha.sum())
            eff=weight*weight/max(float(alpha@alpha),1e-300)
            self._labels[i]=label
            self._alpha[i]=alpha
            self._mass[i]=mass
            self._eff[i]=weight,eff
            self._strength[i]=(alpha*(eff/max(weight,1e-100))/255.).astype('f4')

    def _finish(self,i,seed):
        if seed==-1:return np.empty(0,'i4'),{}
        row=self._meta[i]
        if row[14]:
            # Same tolerance and NumPy tie-breaker as the joint-only batch.
            self.fallback+=1
            result=reference_click(self.p,self.scale,seed)
            return result,self.scale.trace()
        n0,n_eff=map(float,self._eff[i])
        mass=self._mass[i];alpha=self._alpha[i]
        support=self._counts[i,:,0,:]
        inside=self._counts[i,:,1,:]
        j=inside/np.maximum(inside,support+mass-inside).clip(min=1e-8)
        den=max(n0,1e-8)
        bscore=float((j[0]@alpha)/den);cscore=float((j[1]@alpha)/den)
        b=min(max(bscore,1e-10),1-1e-10);c=min(max(cscore,1e-10),1-1e-10)
        bits=float(n0*(c*np.log2(c/b)+(1-c)*np.log2((1-c)/(1-b)))) if c>b else 0.
        selected=bits>1.
        base_n=int(row[12]);candidate_n=int(row[16]);relay=int(row[1])
        if not (1<=base_n<=self.n and 1<=candidate_n<=self.n and relay in (0,1)):
            raise RuntimeError('invalid kernel output')
        n=candidate_n if selected else base_n
        ids=self._ids[i,relay^int(selected),:n].copy()
        detail=dict(route='conditional' if selected else 'base',rank=self.scale.rank,
                    usable=int(np.count_nonzero(alpha)),effective=n0,kish=n_eff,
                    top_view=int(alpha.argmax()) if n0 else -1,top_support=float(mass[alpha.argmax()]) if n0 else 0.,
                    base_n=base_n,candidate_n=candidate_n,base_score=bscore,candidate_score=cscore,bits=bits,
                    waves=int(row[17]),reads=int(row[18]),refused=int(row[19]))
        return ids,detail

    def _invoke(self,block,workers):
        raw=np.asarray(block)
        if raw.ndim!=1 or raw.dtype.kind not in 'iu':raise TypeError('one-dimensional integer seeds required')
        if int(raw.min())< -1 or int(raw.max())>=self.n:raise IndexError('seed outside graph')
        seeds=np.ascontiguousarray(raw,dtype='i4')
        if not 0<len(seeds)<=self.capacity:raise ValueError('invalid chunk length')
        self._posterior(seeds)
        used=self._run(*self._head,seeds.ctypes.data,self._labels.ctypes.data,self._strength.ctypes.data,
                       len(seeds),self.k,workers,*self._tail)
        if used<1:raise RuntimeError(f'native batch error {used}')
        self.used=max(used,self.used)
        return [self._finish(i,int(seed)) for i,seed in enumerate(seeds)]

    def _workers(self,t):
        t=self.threads if t is None else operator.index(t)
        if not 1<=t<=self.threads:raise ValueError('requested more than allocated workers')
        return t

    def clicks(self,seeds,*,threads=None):
        """Return one int32 ID array per input seed, preserving within-wave order."""
        with self._lock:
            t=self._workers(threads)
            self._trace=[];self.fallback=0;self.used=0
            traces=[];out=[];it=iter(seeds);remaining=self.output_limit
            while True:
                take=min(self.capacity,max(1,remaining//(4*self.n)))
                block=list(itertools.islice(it,take))
                if not block:break
                if len(out)+len(block)>self.output_limit//2048:
                    raise MemoryError('too many prompts, use chunks()')
                if len(block)*self.n*4>remaining and len(out):
                    raise MemoryError('possible result set exceeds memory budget, use chunks()')
                for y,z in self._invoke(block,t):
                    out.append(y);traces.append(z);remaining-=y.nbytes
            self._trace=traces
            return out
    def trace(self):
        with self._lock:return [z.copy() for z in self._trace]
    def chunks(self,seeds,*,threads=None):
        t=self._workers(threads)
        it=iter(seeds)
        while True:
            block=list(itertools.islice(it,self.capacity))
            if not block:return
            with self._lock:
                self._trace=[];self.fallback=0;self.used=0
                pairs=self._invoke(block,t)
                self._trace=[z for y,z in pairs]
            yield [y for y,z in pairs],[z.copy()for y,z in pairs]
