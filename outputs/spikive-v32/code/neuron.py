"""V32. Read-only physical graph and native encoder tokens. No mask or prototype enters the current."""
from pathlib import Path
import sys,os,ctypes as ct,time,json
T=Path(__file__).resolve().parents[1]
V=T.parent/'spikive-v31'
sys.path.insert(0,str(V/'free/code'))
from core31 import *
from model30 import ptr
from learn31 import prefix,init
from source31 import deny
code=T/'code'
keys=['b','pair','G','rho','edge','emit','context','crossW','crossB','span','surface','launch']
p=ct.c_void_p;ii=ct.c_int
agreement32=ct.CDLL(str(code/'repeat.so')).repeat32
agreement32.argtypes=[p,p,ii,p,p,ii,ii]+6*[p]
agreement32.restype=ii
solve=ct.CDLL(str(code/'event32.so')).solve32
solve.argtypes=3*[ii]+4*[p]+3*[ct.c_float]+6*[p];solve.restype=ii
def repeat(e,i,j,split,center,sd):
 i=i.contiguous();j=j.contiguous()
 assert i.dtype==j.dtype==e.f.dtype==e.obs.dtype==t.int32 and center.numel()==sd.numel()==1
 assert e.tab.dtype==center.dtype==sd.dtype==t.float32 and j.numel()%i.numel()==0
 y=t.empty_like(j,dtype=t.float32);n=t.empty_like(j)
 err=agreement32(e.obs.data_ptr(),e.f.data_ptr(),split,i.data_ptr(),j.data_ptr(),j.numel()//i.numel(),j.numel(),e.tab.data_ptr(),
     center.data_ptr(),sd.data_ptr(),y.data_ptr(),n.data_ptr(),t.cuda.current_stream().cuda_stream)
 if err:raise RuntimeError(f"co-observation kernel failed {err}")
 return y,n
def fire(seed,dst,w,b,a,G,rho,launch):
 n=len(dst);st=np.empty(2,np.int32)
 assert 0<=seed<n and dst.shape==w.shape==(n,16) and b.shape==a.shape==(n,)
 assert dst.dtype==np.int32 and w.dtype==b.dtype==a.dtype==np.float32
 ids=np.empty(n,np.int32);tick=np.empty_like(ids)
 need=np.empty(n,'u1');seen=np.zeros_like(need);block=seen.copy()
 start=now()
 nout=solve(n,16,seed,*map(ptr,(dst,w,b,a)),G,rho,launch,*map(ptr,(ids,tick,need,st,seen,block)))
 assert 1<=nout<=n and ids[0]==seed
 return dict(ids=ids[:nout].copy(),ticks=tick[:nout].copy(),needs=need[:nout].copy(),seen=seen,block=block,
    updates=int(st[1]),events=int(st[0]),propagate_ms=now()-start)
@t.no_grad()
def scales(e):
 # Four octaves in the fixed 64x64 token lattice. Keep actual responses, no feature embedding.
 x=t.arange(4096,device='cuda',dtype=t.int32)
 dx=(x[:,None]%64-x%64).abs()
 dy=(x[:,None]//64-x//64).abs()
 r=dx.maximum(dy)
 # Area average over each annulus, equal mass per octave. Exclude the stimulated cell.
 contrast=t.zeros_like(r,dtype=t.float32)
 for radius in [1,2,4,8,16]:
    mask=(r>radius//2)&(r<=radius)
    contrast+=mask.float()/mask.sum(1).clamp_min(1)[:,None]*(-.5 if radius==1 else .25)
 contrast-=.5/4096.
 v=t.stack([(tab*contrast).sum(1) for tab in e.tab])
 return (v-v.mean(1,keepdim=True)).reshape(-1,1)
class Evidence(Context):
 def __init__(self,e,R,split):
    super().__init__(e,R,split,'V32')
    self.shared,_=repeat(e,self.i,e.g,split,self.mean,self.sd)
    ok=self.link>-2
    w=ok.sum(1)
    local=t.where(ok,self.link,0.).sum(1)/w.clamp_min(1)
    self.surface=t.where(w>0,local-local[w>0].mean(),0.)
    self.cams=(1<<t.arange(15,device='cuda'))&split
 def query(self,seed):
    j=self.i.new_full(self.i.shape,seed)
    a=self.e.sim(self.i,j,self.sub)
    valid=self.visible&(self.i!=seed)&(a>-2.)
    n=valid.sum();r=t.where(n>0,t.where(valid,a,0.).sum()/n.clamp_min(1),self.mean)
    D=self.wide[seed];center=self.center[seed];null=.5*(D+r+self.sd)
    z=(D-self.pop)-(r-self.mean)
    extent=samples(self.e,self.R,self.i[seed:seed+1],self.sub)[0,0]
    agree,counts=repeat(self.e,self.i,j,self.sub,null,self.sd)
    return dict(x=a,c=center,alt=null,z=z,span=extent,cross=agree,counts=counts)
 def efficacy(self,m):
    return self.link*m['edge']+self.shared*m['crossW']
 def weights(self,m):
    return field(self.e,self.efficacy(m),1.)
 def respond(self,seed,m,weights,dst):
    d=self.query(seed)
    b=current(d['x'],d['c'],d['z'],m)+m['crossB']*d['cross']+m['span']*d['span']+m['surface']*self.surface
    b[~self.visible]=-1000.
    observed=bool(self.visible[seed])
    if not observed:b.fill_(-1000.)
    a=cpu(t.sigmoid(m['emit']*d['x']))
    out=fire(seed,dst,weights,cpu(b),a,m['G'],m['rho'],m['launch'])
    out.update(rho=float(m['rho']),release=float(a[seed]),scale_z=float(d['z']/self.sd) if observed else 0.,observed=observed)
    return out,d
class Net(SharedField):
 @t.inference_mode()
 def __init__(self,s,config):
    self.s=s
    self.e=e=scene(s)
    self.n=e.n
    if config['source']!=e.lock:raise ValueError('source lock mismatch')
    self.ctx=Evidence(e,scales(e),ALL)
    self.models=config['models']
    self.present=self.ctx.present
    self.dst=cpu(e.g);self.x=cpu(e.x)
    self.weights={};self.detail={}
    self.prepare('V32')
    t.cuda.synchronize()
 def recipe(self,mode):
    m=self.models[mode]
    return mode,m,16,m['rho']
 @t.inference_mode()
 def prepare(self,mode):
    if mode not in self.weights:
        self.weights[mode]=self.ctx.weights(self.models[mode])
    return self.weights[mode]
 @t.inference_mode()
 def one(self,seed,mode='V32',report=True):
    m=self.models[mode]
    out,d=self.ctx.respond(seed,m,self.prepare(mode),self.dst)
    if report:
        rep=cpu(d['counts']>1)
        self.detail[seed]=dict(seed_views=int(d['counts'][seed]),repeated=float((out['seen']*rep).sum()/out['seen'].sum()),
                            active_repeated=float(rep[out['ids']].mean()),extent=float(d['span']),launch=float(m['launch']))
    return out
 def fan(self,origin,mode,release):
    m=self.models[mode]
    idx=self.dst[origin]
    v=self.x[idx].astype('f8')-self.x[origin]
    v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-12)
    values=cpu(t.sigmoid(m['edge']*self.ctx.link[origin]+m['crossW']*self.ctx.shared[origin])).astype('f8')
    w=self.weights[mode][origin].astype('f8')
    kernel=(1.+np.clip(v@v.T,-1,1))**3
    assert np.max(abs(kernel@values/kernel.sum(1)-w))<1.e-5
    return dict(origin=int(origin),targets=idx.tolist(),axes=v.tolist(),strengths=values.tolist(),weights=w.tolist(),
                effective=(w*release).tolist(),order=3,total_out=16,extra_out=4)
 def multi(self,pts,mode):
    self.detail.clear()
    y=super().multi(pts,mode)
    y['consensus']=self.detail[y['synapse']['origin']]
    return y

