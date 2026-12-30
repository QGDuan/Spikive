"""CPU-only decoder. One instance per concurrent click thread."""
import ctypes as ct,subprocess,tempfile,functools
from pathlib import Path
import numpy as np
@functools.lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as td:
        dst=Path(td)/'decode.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),'-o',str(dst)],check=True)
        library=ct.CDLL(str(dst))
        run=library.decode
        run.argtypes=[ct.c_void_p]*2+[ct.c_uint32]*3+[ct.c_void_p]*4
        run.restype=ct.c_uint64
        run.persist=library.persist
        run.persist.argtypes=run.argtypes;run.persist.restype=run.restype
        return run
class Packed:
    def __init__(self,path):
        buf=np.fromfile(path,dtype='<u4')
        n,e=map(int,buf[:2])
        if not (0<n<=1<<20 and len(buf)==3+n+e):raise ValueError('bad dimensions')
        self.n=n;self.row=buf[2:3+n];self.edge=buf[3+n:]
        if (self.row[0] or self.row[-1]!=e or np.any(self.row[1:]<self.row[:-1]) or
            np.any((self.edge>>12)>=n) or np.any((self.edge&4095)==0)): raise ValueError('bad CSR')
        self.state=np.zeros((n,3),'u4');self.ids=np.empty(n,'i4')
        self.ends=np.empty(n,'i4');self.nw=np.empty(1,'i4')
        self.head=tuple(a.ctypes.data for a in [self.row,self.edge])
        self.tail=tuple(a.ctypes.data for a in [self.state,self.ids,self.ends,self.nw])
        self.run=native();self.tick=0;self.counter=0
    def click(self,seed):
        if seed==-1:return np.empty(0,'i4'),np.empty(0,'i4'),0
        if not isinstance(seed,(int,np.integer)) or not 0<=seed<self.n:raise ValueError('invalid seed')
        if self.tick+self.n>=2**32:
            self.state.fill(0);self.tick=self.counter=0
        self.counter+=1
        reads=self.run(*self.head,int(seed),self.counter,self.tick,*self.tail)
        k=int(self.nw[0]);self.tick+=k
        ends=self.ends[:k].copy()
        return self.ids[:ends[-1]].copy(),ends,reads

def lossless_pairs(dst,w):
    # Threshold 4095, 1 or 2 or 3+ inputs. Preserve signed magnitudes of
    # deviations about 1/2 in receiver-local order, with ties firing.
    # Opposite margins that cancel give exactly 4095 (fires).
    # Any strictly negative pair sum is <=4094. Minimum code is 1365.
    if np.min(w,initial=1.)<1/3:raise ValueError('two-input coding requires all triples suprathreshold')
    ix=np.flatnonzero(w<1)
    code=np.full(len(w),4095,'<u4')
    if len(ix):
        a=w[ix].astype('f8')-.5
        perm=np.lexsort((a>=0,np.abs(a),dst[ix]))
        d=dst[ix][perm];v=a[perm];m=np.abs(v)
        first=np.r_[True,d[1:]!=d[:-1]]
        # Only a change from a nonnegative to a larger negative magnitude
        # needs an extra rank. At equal magnitude, negatives sort first.
        diff=first|np.r_[False,(v[1:]<0)&(v[:-1]>=0)]
        ranks=np.cumsum(diff)
        ranks-=np.maximum.accumulate(np.where(first,ranks-1,0))
        if ranks.max()>682:raise ValueError('too many incoming weak margins')
        # Spread the codes approximately along the actual distances from 1/2.
        # Only ordering of the magnitudes matters, so cap each gap globally.
        maxrank=ranks.max()
        scale=np.maximum(0,682-maxrank)
        magnitude=ranks+np.rint(np.minimum(m*6,1)*scale)
        code[ix[perm]]=np.where(v>=0,2048+magnitude,2047-magnitude).astype('u4')
    return code

def pack(path,n,src,dst,w,exact=False):
    if n>1<<20 or len(w)>=1<<32:raise ValueError('scene too large for 20+12 packing')
    m=w>0
    src=src[m];dst=dst[m];w=w[m]
    if not (np.isfinite(w).all() and np.all(src[:-1]<=src[1:]) and np.all((dst>=0)&(dst<n))):raise ValueError('invalid edges')
    row=np.r_[0,np.bincount(src,minlength=n).cumsum()].astype('<u4')
    # Never quantize a subthreshold connection into a strong one.
    code=lossless_pairs(dst,w) if exact else np.where(w>=1,4095,np.clip(np.rint(4095*w),1,4094)).astype('<u4')
    with open(path,'wb') as f:
        np.array([n,len(src)],dtype='<u4').tofile(f);row.tofile(f)
        ((dst.astype('<u4')<<12)|code).tofile(f)
    return len(src)
