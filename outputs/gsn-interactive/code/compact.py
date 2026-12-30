"""Lossless compilation for the particular synchronous strong / weak rule, including the learned bias.
Usage: python compact.py MODELS/scan97.npz RESULT.npz [pulse|near_pulse]
A scalar score is not reconstructed. Equivalence is for spike sets at every tick.
"""
from pathlib import Path
import numpy as np,ctypes as ct,subprocess,tempfile,sys
from functools import lru_cache

def compile_edges(row,dst,w,b):
    n=len(b)
    if n>1<<20 or not n or len(dst)>=2**31:raise ValueError('Use the floating-point implementation for larger graphs')
    if (row.shape!=(n+1,) or row[0]!=0 or row[-1]!=len(dst) or dst.shape!=w.shape
        or np.any(np.diff(row.astype('i8'))<0) or not np.all((dst>=0)&(dst<n))
        or row.dtype.kind not in 'iu' or dst.dtype.kind not in 'iu'):raise ValueError('Invalid graph')
    if w.dtype!=np.float32 or b.dtype!=np.float32:raise ValueError('expected float32 weights')
    weak=(w>=.375)&(w<=.5)
    if not np.all((b>=-.89)&(b<=-.75)) or not np.all(weak|((w>=.89)&np.isfinite(w))):raise ValueError('Invalid weight bands')
    if not np.all(w[~weak].astype('f8')>=-b[dst[~weak]].astype('f8')):raise ValueError('strong edge below threshold')
    codes=np.full(len(dst),4095,'i4')
    if weak.any():
        recv=dst[weak]
        m=2*w[weak].astype('f8')+b[recv].astype('f8')
        order=np.lexsort((np.abs(m),recv))
        y=recv[order];z=np.abs(m[order])
        start=np.r_[True,y[1:]!=y[:-1]]
        distinct=start|np.r_[False,z[1:]!=z[:-1]]
        ranks=distinct.cumsum()
        ranks-=np.maximum.accumulate(np.where(start,ranks-1,0))
        if ranks.max()>2047:raise ValueError('Too many distinct ranks at a receiver')
        codes[np.flatnonzero(weak)[order]]=2047+np.sign(m[order]).astype('i4')*ranks
    edge=(dst.astype('u4')<<12)|codes.astype('u4')
    return np.ascontiguousarray(row,dtype='i4'),edge

@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/'compact.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),'-o',str(so)],check=True)
        lib=ct.CDLL(str(so))
        func=lib.decode;p=ct.c_void_p;k=ct.c_int
        func.argtypes=[p,p,k,p,k,p,p,p];func.restype=ct.c_longlong
        return func

class Decoder:
    def __init__(self,row,edge):
        self.row=np.ascontiguousarray(row,'i4')
        self.edge=np.ascontiguousarray(edge,'u4')
        n=len(self.row)-1
        if not (0<n<=1<<20 and self.row.shape==(n+1,) and self.edge.ndim==1 and self.row[0]==0 and self.row[-1]==len(self.edge)
            and np.all(self.row[1:]>=self.row[:-1]) and np.all((self.edge>>12)<n)):raise ValueError('invalid compact graph')
        self.cells=np.zeros((n,3),'i4')
        self.ids=np.empty(n,'i4');self.ends=np.empty(n,'i4');self.count=np.empty(1,'i4')
        self.stamp=0;self.decode=library()
        self.inputs=(self.row.ctypes.data,self.edge.ctypes.data)
        self.ptr=self.cells.ctypes.data
        self.out=tuple(x.ctypes.data for x in [self.ids,self.ends,self.count])
    def click(self,seed):
        if not isinstance(seed,(int,np.integer)) or not 0<=seed<len(self.ids):raise ValueError('invalid seed')
        if self.stamp==2**31-1:self.cells.fill(0);self.stamp=0
        self.stamp+=1
        reads=self.decode(*self.inputs,int(seed),self.ptr,self.stamp,*self.out)
        ends=self.ends[:self.count[0]].copy()
        return self.ids[:ends[-1]].copy(),ends,reads

if __name__=='__main__':
    mode=sys.argv[3] if len(sys.argv)>3 else 'pulse'
    if mode not in ('pulse','near_pulse'):raise ValueError('Synchronous mode only')
    with np.load(sys.argv[1]) as z:
        row,edge=compile_edges(*[z[mode+'_'+k] for k in ('row','dst','W','Bn')])
        np.savez_compressed(sys.argv[2],row=row,edge=edge)
