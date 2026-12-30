"""One shared engine for the web UI, arbitrary 3D prompt lists, and one-ray blind evaluation."""
from pathlib import Path
import sys
from common import *
import ctypes as C
p=C.c_void_p;i=C.c_int;dbl=C.c_double
lib=C.CDLL(str(Z/'work/step.so'))
lib.create.argtypes=[i,i]+[p]*11;lib.create.restype=p
lib.drop.argtypes=[p];lib.drop.restype=None
lib.query.argtypes=[p,i,p,p,i,i,dbl,dbl]+[p]*5;lib.query.restype=None
def ptr(a):return a.ctypes.data
keys='n fired same cross read_same read_cross touched events waves overlap block relay_first member_first'.split()
names='w retention_logit emitter slope bias similarity prompt receiver length_gain'.split()
gates='retention_contrast retention_prompt retention_receiver retention_logL retention_current'.split()
modes=('Adaptive','Static','Instant','Fixed','Hold','Outbound')
class Field:
 def __init__(self,rec,arm='Adaptive',root=None):
    t0=time.perf_counter()
    tag,raw,obs,flags,best,g,h,ms=rec
    if arm not in modes:raise ValueError(arm)
    base=arm if arm in ['Fixed','Static'] else 'Adaptive'
    r=(root or Z/'models')/f'{tag}_{base}'
    a=read(r.with_suffix('.json'));self.n=n=len(g);self.arm=arm
    assert a['teacher']=='sam2' and a['scene']+'_sam2'==tag and a['tokens']==h and a['lookup']==sha(obs) and a['graph']==sha(g)
    assert a['arm']==base and a['n']==n
    with np.load(r.with_suffix('.npz'),allow_pickle=False)as z:data={k:z[k]for k in z.files}
    assert {k:sha(v)for k,v in data.items()}==a['fields']
    self.start,self.targets,self.w,self.logr,self.mode,self.kernel,self.field=arr=[data[k] for k in 'start indices W distance mode kernel field'.split()]
    self.g=g
    assert self.field.shape==(n,4) and sha(self.field[:,:3])==a['xyz'] and np.isfinite(self.field).all()
    assert self.kernel.shape==(n,16) and len(self.start)==n+1 and self.start[0]==0 and (np.diff(self.start)>=0).all()
    assert self.targets.min()>=0 and self.targets.max()<n and self.w.min()>0 and self.w.max()<=1.0001
    assert all(len(v)==self.start[-1] for v in arr[1:5])
    assert [v.dtype.str for v in arr]==['<i4','<i4','<f4','<f4','|u1','<f4','<f4']
    par=np.array([a['weights'][k] for k in names]+[a['energy'][2],1.]+[a['weights'][k] for k in gates]+[a['origin']],'f8')
    self.par=par;self.memory={'Instant':0.,'Hold':1.}.get(arm,-1.)
    self.refs=[raw,obs,flags,best(32767),*arr[:5],self.field,par]
    assert all(v.flags.c_contiguous for v in self.refs) and raw.dtype==np.float32
    assert -1<=self.memory<=1 and all(v.dtype==np.int32 for v in self.refs[1:4])
    self.ids=np.empty(n,'i4');self.bits=np.empty((n+7)//8,'u1')
    self.stats=np.empty(len(keys),'i4');self.timer=np.empty(5,'f8');self.hist=np.empty((n,3),'i4')
    self.net=lib.create(n,len(raw),*map(ptr,self.refs));assert self.net
    self.create_ms=1000*(time.perf_counter()-t0)
 def close(self):
    if self.net:lib.drop(self.net);self.net=None
 def click(self,seed,diagnostics=True,prune=True,gain=None,memory=None):
    if not -1<=seed<self.n:raise ValueError('Bad seed')
    return self.multi([] if seed==-1 else [(int(seed),1)],diagnostics,prune,gain,memory)
 def multi(self,points,diagnostics=True,prune=True,gain=None,memory=None):
    if not self.net:raise ValueError('Closed')
    if not 0<=len(points)<=32 or any(type(z)!=int or type(l)!=int or not 0<=z<self.n or l not in (0,1)for z,l in points):raise ValueError('Bad prompt')
    if len(dict(points))!=len(points):raise ValueError('One sign per physical id')
    coords=sorted(points)
    seeds=np.array([z for z,l in coords],'i4');signs=np.array([l for z,l in coords],'i4')
    amp=1. if gain is None else float(gain);rho=self.memory if memory is None else float(memory)
    assert (rho==-1 or 0<=rho<=1) and 0<=amp<1000
    lib.query(self.net,len(coords),ptr(seeds),ptr(signs),int(self.arm=='Outbound'),int(prune),amp,rho,ptr(self.ids),
            ptr(self.bits)if diagnostics else None,ptr(self.stats),ptr(self.timer),ptr(self.hist)if diagnostics else None)
    out=dict(zip(keys,map(int,self.stats)));n=out['n']
    out.update(ms=float(self.timer[0]),terminal=0,relay_only=0,seed=next((z for z,l in points if l),-1))
    assert n==out['fired']==out['overlap']==out['same']+out['cross']+int(signs.sum()) and n<=out['touched']<=self.n
    out['retention']=dict(updates=int(self.timer[1]),mean=float(self.timer[2]),low=float(self.timer[3]),high=float(self.timer[4]))
    if diagnostics:
        ids=self.ids[:n].copy()
        out.update(ids=ids,relay=ids,touch=self.bits.copy(),history=self.hist[:out['waves']].copy())
    return out
 def synapse(self,origin):
    k=self.g[origin];directions=self.field[k,:3].astype('f8')-self.field[origin,:3]
    directions/=np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-12)
    u=self.kernel[origin].astype('f8')
    sh=(1.+np.clip(directions@directions.T,-1,1))**3
    base=(sh@u)/np.maximum(sh.sum(1),1e-18)*u
    lo,hi=self.start[origin:origin+2];pos={j:l for l,j in enumerate(self.targets[lo:hi],int(lo))}
    weights=np.array([float(self.w[pos[j]]) if j in pos else 0. for j in k])
    assert np.max(abs(weights-base))<3e-5,(origin,weights,base)
    effect=[float(self.w[pos[j]]/(1.+np.exp(self.par[8]*(self.logr[pos[j]]-self.field[origin,3]))))if j in pos else 0. for j in k]
    return dict(origin=int(origin),targets=k.tolist(),axes=directions.tolist(),strengths=u.tolist(),weights=weights.tolist(),
                effective=effect,order=3,total_out=int(hi-lo))
