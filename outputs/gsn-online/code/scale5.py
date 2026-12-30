"""CPU scale proposal expert for an FHGS pulse circuit.

Inputs are the training-view token dictionary, the original sparse synapses and
frozen projected features. No labels, object names or pixel positions are used.
"""
from __future__ import annotations
from pathlib import Path
import ctypes as ct
import functools,struct,tempfile,subprocess
import numpy as np

@functools.lru_cache(None)
def _native():
    with tempfile.TemporaryDirectory() as folder:
        dst=Path(folder)/'scale5.so'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',
                        str(Path(__file__).with_suffix('.cpp')),'-o',str(dst)],check=True)
        lib=ct.CDLL(str(dst))
        p,u,q=ct.c_void_p,ct.c_uint32,ct.c_char_p
        lib.pool5.argtypes=[q,p,u,p]
        lib.pool5.restype=None
        lib.spread5.argtypes=[q,p,p,p,p,p,u,u,p,p,p,p]
        lib.spread5.restype=u
        lib.measure5.argtypes=[q,p,p,u,p,p]
        lib.measure5.restype=None
    return lib

def ptr(a):return a.ctypes.data
class Scale5:
    """One instance per CPU worker. d is a matching validated Temporal instance."""
    def __init__(self,sc,d,path,policy=None):
        self.d=d;self.sc=sc;self.path=Path(path);self.native=_native()
        self.n,self.k=n,k=struct.unpack_from('<II',d.buf)
        assert d.n==n and 0<k<=32
        if policy is None:
            self.window=np.ascontiguousarray(d.model[0],dtype='u1')
            self.cut=np.full(n,50,dtype='u1')
        else:
            policy=np.asarray(policy)
            if policy.shape!=(3,n) or policy.dtype!=np.uint8:raise ValueError('expected online (3,n) byte policy')
            self.window,self.cut=(np.ascontiguousarray(policy[i]) for i in (0,2))
        if not np.isin(self.window,[0,1,3]).all() or self.cut.min()<1 or self.cut.max()>100:
            raise ValueError('invalid temporal parameters')
        f=np.ascontiguousarray(np.load(self.path/'obs/scene.npz')['f'],np.float32)
        assert f.ndim==2 and len(f)==n and np.isfinite(f).all()
        # Normalization is applied to a private query cache, not to GS parameters.
        f/=np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1.e-8)
        self.f=f
        moment=f.T@f/n;mu=f.mean(0,dtype=np.float64)
        self.background=mu;self.variance=max(1.e-6,1.-float(mu@mu))
        cov=moment-np.outer(mu,mu)
        self.rank=float(np.clip(cov.trace()**2/max(float(np.square(cov).sum()),1.e-12),1,f.shape[1]))
        self.winner=np.empty((k,n),'u2');self.c=np.empty((k,n),'u1')
        self.offset=np.empty(k,'i4');qualities=[];b=d.buf;offset=8;total=0
        for v in range(k):
            h,w,l=struct.unpack_from('<III',b,offset);offset+=12
            self.offset[v]=total;total+=w;qualities.append(np.frombuffer(b,'u1',w,offset));offset+=w
            keys=np.ndarray((h,),'<u2',b,offset,(l+2,));offset+=h*(l+2)
            ix=np.frombuffer(b,'<u2',n,offset);offset+=2*n
            self.winner[v]=keys[ix]
            self.c[v]=np.frombuffer(b,'u1',n,offset);offset+=n
        assert offset==len(b)
        self.quality=np.concatenate(qualities).astype(np.float64)/255.
        pooled=np.zeros((total,f.shape[1]+1),np.float32)
        self.native.pool5(d.buf,ptr(f),f.shape[1],ptr(pooled))
        self.mass=pooled[:,-1].astype('f8')
        self.sums=np.ascontiguousarray(pooled[:,:-1])
        self.cells=np.zeros((n,6),'<u4')
        self.counter=0;self.scratch=np.empty(n,'i4');self.direct=np.empty(n,'i4')
        self.last={}
    def posterior(self,s):
        label=self.winner[:,s].astype('u4')
        index=self.offset+label.astype('i4');conf=self.c[:,s].astype('f8')/255.
        quality=self.quality[index];mass=self.mass[index]
        ok=(conf>0)&(quality>0)&(mass>conf)
        # Predict the seed by its peers only (leave-one-out). A unit pseudo-
        # observation at zero regularizes the directional variance.
        mean=(self.sums[index]-conf[:,None]*self.f[s])/(1.+mass-conf)[:,None].clip(min=1.)
        v=np.clip(1.-(mean*mean).sum(1),1e-6,1.)
        err=np.square(self.f[s]-mean).sum(1)
        ll=-.5*self.rank*(np.log(v)+err/v)
        # Confidence relative to the best leave-one-out peer model and
        # the scene background. A uniformly bad collection of proposals is
        # not automatically assigned one full view of evidence.
        null=-.5*self.rank*(np.log(self.variance)+np.square(self.f[s]-self.background).sum()/self.variance)
        att=np.zeros_like(ll)
        if ok.any():att[ok]=np.exp(ll[ok]-np.logaddexp(ll[ok].max(),null))
        alpha=att*quality*conf
        return label,alpha,mass,ll
    def _measure(self,ids,label,alpha,mass):
        support=np.zeros(self.k,'f8');inside=np.zeros_like(support)
        self.native.measure5(self.d.buf,ptr(label),ptr(ids),len(ids),ptr(support),ptr(inside))
        j=inside/np.maximum(inside,support+mass-inside).clip(min=1e-8)
        return float((j@alpha)/max(alpha.sum(),1e-8))
    def click(self,seed,base=None,direct=True):
        if seed==-1:
            self.last={}
            return {k:np.empty(0,'i4') for k in (['scale','proposal'] if direct else ['scale'])}
        if not isinstance(seed,(int,np.integer)) or not 0<=seed<self.n:raise ValueError('invalid seed')
        if base is None:base=self.d.click(seed,'guarded')[0]
        base=np.ascontiguousarray(base,'i4')
        if base.ndim!=1 or not len(base) or base[0]!=seed or base.max()>=self.n or base.min()<0:
            raise ValueError('invalid base mask')
        label,alpha,mass,ll=self.posterior(seed)
        strengths=(alpha/255.).astype('f4')
        info=np.zeros(4,'u8')
        self.counter+=1
        if self.counter>=2**32:self.cells.fill(0);self.counter=1
        n=self.native.spread5(self.d.buf,ptr(label),ptr(strengths),ptr(self.d.remote),
                             ptr(self.window),ptr(self.cells),seed,self.counter,
                             ptr(self.scratch),ptr(info),ptr(self.cut),ptr(self.direct) if direct else None)
        candidate=self.scratch[:n].copy()
        bscore=self._measure(base,label,alpha,mass)
        cscore=self._measure(candidate,label,alpha,mass)
        # One-sided Bernoulli information gain in bits at fractional effective
        # view count. Spend one binary choice only if the evidence repays it.
        # This is a compression-inspired risk score, not a calibrated p-value.
        b=min(max(bscore,1e-10),1-1e-10);c=min(max(cscore,1e-10),1-1e-10)
        bits=float(alpha.sum()*(c*np.log2(c/b)+(1-c)*np.log2((1-c)/(1-b)))) if c>b else 0.
        selected=bits>1.
        self.last=dict(route='conditional' if selected else 'base',rank=self.rank,
                       usable=int(np.count_nonzero(alpha)),effective=float(alpha.sum()),
                       top_view=int(alpha.argmax()) if alpha.sum() else -1,
                       top_support=float(mass[alpha.argmax()]) if alpha.sum() else 0.,
                       base_n=len(base),candidate_n=int(n),base_score=bscore,candidate_score=cscore,bits=bits,
                       waves=int(info[0]),reads=int(info[1]),refused=int(info[2]))
        z={'scale':candidate if selected else base}
        if direct:z['proposal']=self.direct[:int(info[3])].copy()
        return z
    def trace(self):return dict(self.last)
