"""Click-conditioned inhibition by the seed's continuous synapse, no runtime voting."""
from rbf_engine import *
OUT=Path(__file__).resolve().parents[1]
@functools.lru_cache(None)
def focus_native():
    with tempfile.TemporaryDirectory() as td:
        dst=Path(td)/'focus.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),'-o',str(dst)],check=True)
        f=ct.CDLL(str(dst)).focus
        p=ct.c_void_p;u=ct.c_uint32
        f.argtypes=[p,p,u,u,u,p,p,p,p,p,p,ct.c_double,ct.c_double]
        f.restype=ct.c_uint64
        return f
class Focus(Packed):
    def __init__(self,sc,core='rbf',level=.85,threshold=.50,cache=None):
        base=OUT/'models'
        super().__init__(base/f'{sc}_{core}.bin')
        self.check=focus_native()
        if cache is None:
            self.xyz=np.ascontiguousarray(np.load(OUT.parent/'gsn-interactive/models'/f'{sc}.npz')['xyz'],'f4')
            trust=np.fromfile(base/f'{sc}_trust.bin','u1')
            valid=trust/255.>=level
            field=np.load(base/f'{sc}_field.npz')
            self.index=np.full(self.n,-1,'i4');self.index[valid]=np.arange(int(valid.sum()))
            self.r=field['r'][valid,0];self.c=field['c'][valid]
        else:
            with np.load(cache,allow_pickle=False) as a:
                self.xyz=np.ascontiguousarray(a['xyz'],'f4')
                self.c=np.ascontiguousarray(a['c'],'f2')
                self.r=np.ascontiguousarray(a['r'],'f4')
                self.index=np.ascontiguousarray(a['index'],'i4')
        if (self.index.shape!=(self.n,) or self.r.ndim!=1 or np.any(self.index < -1)
                or np.any(self.index>=len(self.r)) or not np.all(self.r>0)):
            raise ValueError("invalid field index")
        if self.xyz.shape!=(self.n,3) or self.c.shape!=(len(self.r),5,9) or len(self.index)!=self.n:raise ValueError('inconsistent focus data')
        self.threshold=threshold
    def export(self,path):
        np.savez(path,index=self.index,xyz=self.xyz,r=self.r,c=self.c)
    def click(self,seed):
        if seed==-1:return super().click(seed)
        if not 0<=seed<self.n:raise ValueError('invalid seed')
        j=self.index[seed]
        if j<0:return super().click(seed)
        if self.tick+self.n>=2**32:
            self.state.fill(0);self.tick=self.counter=0
        self.counter+=1
        c=self.c[j].astype('f8')
        reads=self.check(*self.head,int(seed),self.counter,self.tick,*self.tail,self.xyz.ctypes.data,c.ctypes.data,float(self.r[j]),self.threshold)
        k=int(self.nw[0]);self.tick+=k
        ends=self.ends[:k].copy()
        return self.ids[:ends[-1]].copy(),ends,reads
OPTIONS={
    'openF':('solid',.75,.05),'midF':('solid',.75,.25),'strictF':('solid',.75,.50),
    'lowF':('solid',.65,.25),'hiF':('solid',.85,.25),'rawF':('solid',.0,.25),
    'noLong':('shape',.75,.25),'wideF':('wide',.75,.25),'riskyF':('reach',.75,.25)
}
OPTIONS['focus']=('rbf',.85,.50)
