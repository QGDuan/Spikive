"""Optional multi-view inhibition for sparse two-stage propagation. CPU only."""
import zlib,json
from rbf_engine import *
OUT=Path(__file__).resolve().parents[1]
LAB=OUT if (OUT/'tokens').is_dir() else OUT.parent/'gsn-lab'

def check_table(data,n):
    # Validate all offsets consumed by the native, little-endian decoder.
    import struct
    m,k=struct.unpack_from('<II',data)
    if n!=m or not 1<=k<=32:raise ValueError('invalid scene or view count')
    off=8
    for _ in range(k):
        h,w,b=struct.unpack_from('<III',data,off)
        off+=12
        stride=b+2
        end=off+w+h*stride+3*n
        if (end>len(data) or not 1<=h<=65536 or not 1<=w<=1+8*b or
                stride*h>=2**31 or data[off]!=0):
            raise ValueError('invalid table dimensions')
        codes=np.ndarray((h,),'<u2',data,off+w,(stride,))
        ix=np.frombuffer(data,'<u2',n,off+w+h*stride)
        if codes.max()>=w or ix.max()>=h:raise ValueError('invalid view index')
        off=end
    if off!=len(data):raise ValueError('unexpected trailing data')

@functools.lru_cache(None)
def relay_native():
    with tempfile.TemporaryDirectory() as td:
        dst=Path(td)/'relay.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),'-o',str(dst)],check=True)
        f=ct.CDLL(str(dst)).relay
        p=ct.c_void_p;u=ct.c_uint32
        f.argtypes=[ct.c_char_p,p,p,u,u,u,p,p,u,p,p,p,p,p,u,u,p]
        f.restype=ct.c_uint64
        return f
class Relay:
    def __init__(self,sc,core='rbf',remote='relay',opts=12,threshold=53):
        base=OUT/'models'
        self.core=Packed(base/f'{sc}_{core}.bin')
        self.remote=Packed(base/f'{sc}_{remote}.bin')
        self.n=n=self.core.n
        self.buf=zlib.decompress((LAB/'tokens'/f'{sc}.bin').read_bytes())
        self.stats=np.fromfile(base/f'{sc}_stats.bin','<f4').reshape(n,2)
        if int.from_bytes(self.buf[:4],'little')!=n or n!=self.remote.n:raise ValueError('network mismatch')
        check_table(self.buf,n)
        pars=json.loads((LAB/'metrics/gates.json').read_text())['pulse']
        d=pars.get('room' if sc=='lounge' else sc,pars['full'])
        self.params=np.array([*d['W'],d['B']],'f8')
        if (self.params.shape!=(9,) or not np.isfinite(self.params).all()
                or not np.isfinite(self.stats).all() or np.any(self.stats[:,0]<1)
                or np.any(self.stats[:,0]>n)):
            raise ValueError('invalid gate inputs')
        self.cells=np.zeros((n,5),'u4');self.meta=np.zeros(4,'i4')
        self.run=relay_native();self.tick=0;self.counter=0
        self.head=(self.buf,*self.remote.head)
        self.mid=(self.cells.ctypes.data,self.core.ids.ctypes.data)
        self.tail=tuple(a.ctypes.data for a in [self.remote.ids,self.remote.ends,self.meta,self.params,self.stats])
        self.trust=np.fromfile(base/f'{sc}_trust.bin','u1')
        if len(self.trust)!=self.n:raise ValueError('invalid trust data')
        self.trust_ptr=self.trust.ctypes.data
        self.threshold=threshold;self.opts=opts
    def click(self,seed):
        x=self.core.click(seed)
        self.local_n=len(x[0])
        if seed<0:self.meta.fill(0);return x
        if self.tick+self.n>=2**32:
            self.cells.fill(0);self.tick=self.counter=0
        self.counter+=1
        extra=self.run(*self.head,int(seed),self.counter,self.tick,*self.mid,len(x[0]),*self.tail,self.opts,self.threshold,self.trust_ptr)
        if extra==2**64-1:raise ValueError('too many views')
        k=int(self.meta[0])
        if not k:return x
        self.tick+=k
        ends=self.remote.ends[:k].copy()
        return self.remote.ids[:ends[-1]].copy(),ends,x[2]+extra
TESTS={
    'localRecur':('shape','wide',0,53),'bridgeRecur':('sparse','wide',0,53),
    'noGate':('shape','wide',1,53),'noLearn':('shape','wide',2,53),
    'loose':('shape','wide',0,45),'tight':('shape','wide',0,62),
    'isoRecur':('rad','wrad',0,53),'noField':('oldpack','wzero',0,53),
    'relay':('rbf','relay',12,53)
}
TESTS.update({
 'amp':('shape','boost',0,53),'sprouted':('solid','boost',0,53),
 'lean':('shape','thin',0,53),'selfstop':('solid','boost',2,53),
 'compactR':('solid','thin',0,53),'baseA':('solid','boost',0,49)
})
TESTS.update({
 'clipR':('solid','boost',4,53),'growR':('solid','boost',8,53),
 'unsup':('solid','boost',14,53),'thinR':('solid','thin',12,53),
 'calm':('solid','boost',12,49),'guarded':('solid','boost',12,57),
 'learnOnly':('shape','boost',12,53)
})
