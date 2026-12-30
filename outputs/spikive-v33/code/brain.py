"""Nested spike trains with bounded inhibitory current from earlier discharge. No label inputs."""
from compass import *
joint=keys+['inhibit','adapt','neighbors']
narrow=ct.CDLL(str(code/'event33.so')).solve33
narrow.argtypes=3*[ii]+4*[p]+3*[ct.c_float]+[p,ct.c_float,p]+6*[p]
narrow.restype=ii
def fine(seed,dst,w,b,a,G,rho,launch,debt,adapt,large):
 n=len(dst);st=np.empty(2,np.int32)
 assert 0<=seed<n and dst.shape==w.shape==(n,16)and b.shape==a.shape==debt.shape==(n,)
 assert dst.dtype==np.int32 and w.dtype==b.dtype==a.dtype==debt.dtype==np.float32 and adapt>=0
 ids=np.empty(n,np.int32);tick=np.empty_like(ids)
 need=np.empty(n,'u1');seen=np.zeros_like(need);block=seen.copy()
 start=now()
 permitted=np.full(n,np.iinfo('i4').max,np.int32);permitted[large['ids']]=large['ticks']
 nout=narrow(n,16,seed,*map(ptr,(dst,w,b,a)),G,rho,launch,ptr(debt),adapt,ptr(permitted),*map(ptr,(ids,tick,need,st,seen,block)))
 assert 1<=nout<=len(large['ids']) and ids[0]==seed
 assert (permitted[ids[:nout]]<=tick[:nout]).all()
 return dict(ids=ids[:nout].copy(),ticks=tick[:nout].copy(),needs=need[:nout].copy(),seen=seen,block=block,
    updates=int(st[1]),events=int(st[0]),propagate_ms=now()-start)
def prior_mean(out,signal,known,tick):
    ids=gpu(out['ids'])
    weighted=t.where(known[ids],signal[ids],0.).double().cumsum(0)
    num=known[ids].long().cumsum(0)
    end=gpu(np.searchsorted(out['ticks'],tick,'left')-1)
    return (weighted[end]/num[end].clamp_min(1)).float()
class Circuit(Angular):
 def __init__(self,e,R,split):
    super().__init__(e,R,split)
    ok=self.link>-2
    self.mean_local=t.where(ok,self.link,0.).sum(1)/ok.sum(1).clamp_min(1)
    self.local_valid=ok.any(1)
 def query(self,seed):
    d=super().query(seed)
    x=d['x'];ok=self.visible&(x>-2.)
    # Missing co-visibility has no sign. Use the center when there are no observed neighbours.
    nmean=t.cat([source_mean(x,g,x[k:k+len(g)])for k,g in zip(range(0,len(x),98304),self.e.g.split(98304))])
    valid=ok&self.local_valid
    d['known']=valid
    d['near']=t.where(ok,nmean-x,0.)
    loss=(self.mean_local-nmean).relu()
    d['debt']=t.where(valid,loss/(loss+self.sd),0.)
    d['debt'][seed]=0.
    d['span']=d['angles'][1]
    return d
 def pair(self,seed,m,weights,dst,d=None):
    if d is None:d=self.query(seed)
    b=current(d['x'],d['c'],d['z'],m)+m['crossB']*d['cross']+m['span']*d['span']+m['surface']*self.surface.clamp_max(0.)+m['neighbors']*d['near']
    b[~self.visible]=-1000.
    observed=bool(self.visible[seed])
    if not observed:b.fill_(-1000.)
    amp=cpu(t.sigmoid(m['emit']*d['x']))
    raw=cpu(b);debt=cpu(d['debt'])
    whole=fire(seed,dst,weights,raw,amp,m['G'],m['rho'],m['launch'])
    part=fine(seed,dst,weights,raw-np.float32(m['inhibit'])*debt,amp,m['G'],m['rho'],m['launch'],debt,m['adapt'],whole)
    for o in (whole,part):
        o.update(rho=float(m['rho']),release=float(amp[seed]),scale_z=float(d['z']/self.sd) if observed else 0.,observed=observed)
    return whole,part,d
def source_mean(x,g,fallback):
 h=x[g];ok=h>-2.
 return t.where(ok.any(1),t.where(ok,h,0.).sum(1)/ok.sum(1).clamp_min(1),fallback)
class Dual(ModelC):
 @t.inference_mode()
 def __init__(self,s,cfg):
    self.s=s;self.e=e=scene(s);self.n=e.n
    if cfg['source']!=e.lock:raise ValueError('raw SAM2 mismatch')
    self.ctx=Circuit(e,apertures(e),ALL)
    self.models=cfg['models'];self.present=self.ctx.present
    self.dst=cpu(e.g);self.x=cpu(e.x);self.weights={};self.detail={}
    t.cuda.synchronize()
 @t.inference_mode()
 def pair(self,seed,k,d=None):
    return self.ctx.pair(seed,self.models[k],self.prepare(k),self.dst,d)

