"""One SAM2 field. User-initiated queries never need a training object, mask or reference."""
from common import *
import ctypes as C
p=C.c_void_p;i=C.c_int;dbl=C.c_double
lib=C.CDLL(str(Z/'work/step.so'))
lib.create.argtypes=[i,i,i]+[p]*8;lib.create.restype=p
lib.drop.argtypes=[p];lib.drop.restype=None
lib.query.argtypes=[p,i,i,i,dbl,dbl]+[p]*6;lib.query.restype=None
def ptr(a):return a.ctypes.data
keys='n fired same cross read_same read_cross touched events waves overlap block relay_first member_first'.split()
names='w rho emitter scale gR simR costR gM simM costM bR bM futureSim futureCost'.split()
modes={'Dual':0,'Tied':2,'Additive':1,'RelayMask':3,'MemberOnly':2,'NoMemory':0,'ShuffleW':0,'NoGain':0,'NoPreview':4}
class Field:
 def __init__(self,rec,arm='Dual',root=None):
    t0=time.perf_counter()
    tag,raw,obs,flags,best,g,h,ms=rec
    base=arm if arm in ['Additive','Tied']else 'Dual'
    r=(root or Z/'models')/f'{tag}_{base}'
    a=read(r.with_suffix('.json'));self.n=n=len(g);self.arm=arm
    assert a['teacher']=='sam2' and a['scene']+'_sam2'==tag and a['tokens']==h and a['lookup']==sha(obs)and a['graph']==sha(g)
    assert a['arm']==base and a['n']==n
    with np.load(r.with_suffix('.npz'))as z:W,op=z['W'],z['stimulus']
    assert W.shape==(n,16)and W.dtype==op.dtype==np.float32 and op.shape==(n,13)
    assert sha(W)==a['W'] and sha(op)==a['stimulus'] and sha(op[:,:3])==a['xyz']
    assert W.min()>=0 and W.max()<1.0001 and np.isfinite(op).all()
    if arm=='ShuffleW':
        # Rotate the conductances among present inputs of each receiver, leaving silent inputs and sums intact.
        ii,jj=np.nonzero(W>0);v=W[ii,jj];j=np.arange(len(v));nxt=np.roll(j,-1)
        ends=np.r_[np.flatnonzero(ii[1:]!=ii[:-1]),len(ii)-1]
        nxt[ends]=np.r_[0,ends[:-1]+1]
        W[ii,jj]=v[nxt]
    par=np.array([a['weights'][k] for k in names],'f8')
    self.par=par;self.memory=float(par[1])if arm!='NoMemory'else 0.
    self.mode=modes[arm];self.scale=0. if arm=='NoGain'else 1.
    self.refs=[raw,obs,flags,best(32767),g,W,op,par]
    assert all(v.flags.c_contiguous for v in self.refs)
    assert 0<=self.memory<=1 and all(v.dtype==np.int32 for v in self.refs[1:5])
    self.ids=np.empty(n,'i4');self.sent=np.empty(n,'i4');self.bits=np.empty((n+7)//8,'u1')
    self.stats=np.empty(len(keys),'i4');self.timer=np.empty(1,'f8');self.hist=np.empty((n,3),'i4')
    self.net=lib.create(n,256,len(raw),*map(ptr,self.refs));assert self.net
    self.create_ms=1000*(time.perf_counter()-t0)
 def close(self):
    if self.net:lib.drop(self.net);self.net=None
 def click(self,seed,diagnostics=True,prune=True,gain=None,memory=None):
    assert self.net and -1<=seed<self.n
    amp=self.scale if gain is None else float(gain);rho=self.memory if memory is None else float(memory)
    assert 0<=rho<=1 and 0<=amp<1000
    lib.query(self.net,int(seed),self.mode,int(prune),amp,rho,ptr(self.ids),
            ptr(self.sent)if diagnostics else None,ptr(self.bits)if diagnostics else None,
            ptr(self.stats),ptr(self.timer),ptr(self.hist)if diagnostics else None)
    out=dict(zip(keys,map(int,self.stats)));n=out['n'];r=out['fired']
    out.update(ms=float(self.timer[0]),terminal=n-out['overlap'],relay_only=r-out['overlap'],seed=int(seed))
    assert 0<=out['overlap']<=min(n,r) and n+r-out['overlap']<=out['touched']<=self.n
    assert n==out['read_same']+out['read_cross']+int(seed>=0) and r==out['same']+out['cross']+int(seed>=0)
    if diagnostics:
        out.update(ids=self.ids[:n].copy(),relay=self.sent[:r].copy(),touch=self.bits.copy(),history=self.hist[:out['waves']].copy())
    return out
