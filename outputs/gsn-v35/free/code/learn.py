"""Isolation boundary. Training sees raw SAM2 image_encoder tokens, calibrated address maps and XYZ only."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import numpy as np,ctypes as C,sys,time,os
import torch as t
from scipy.optimize import minimize
L=Path(__file__).resolve().parents[1];O=L.parents[1];Y=Path((_sp_data + '/gsn-v35/free'))
sys.path.insert(0,str(O/'gsn-v29/code'))
from common import load,sha,hd,D,read,save,check_inputs,SCENES,xyz_of
p=C.c_void_p;ii=C.c_int
lib=C.CDLL(str(O/'gsn-v29/work/current.so'))
lib.calculate.argtypes=[p,ii,p,p,p,ii,p,p,ii,ii,p,p];lib.calculate.restype=ii
def gpu(a):return t.as_tensor(a,device='cuda').contiguous()
def cpu(a):return a.detach().cpu().contiguous().numpy()
A=0x5555;H=0x2aaa;ALL=A|H
def unit(x):return t.nn.functional.normalize(x,dim=-1)
def projection(x,g,i):
    v=unit(x[g[i]]-x[i,None])
    d=(1+t.bmm(v,v.transpose(1,2)).clamp(-1,1))**3
    return d/d.sum(-1,keepdim=True).clamp_min(1e-12)
class Input:
 def __init__(self,s):
    z,raw,obs,flags,best,g,hashes,ms=load(s)
    x=xyz_of(s,'sam2');self.s=s;self.n=len(g)
    self.token,self.obs,self.f,self.x,self.g=map(gpu,(raw,obs,flags,x,g))
    self.best={k:gpu(best(k))for k in (A,H,ALL)}
    self.lock=dict(scene=s,n=self.n,xyz=sha(x),grid=sha(obs),flags=sha(flags),tokens=hashes,physical=sha(g))
    with np.load(D/f'graph/{z}.npz')as f:self.q,self.ac=gpu(f['q']),gpu(f['a'])
    gmeta=read(D/f'graph/{z}.json')
    assert self.lock['xyz']==gmeta['xyz'] and sha(g)==gmeta['graph']
    rng=np.random.default_rng(3500)
    self.null={}
    for k in [A,H,ALL]:
        z=self.dist(self.q,self.q[gpu(rng.permutation(len(self.q)))],k)
        self.null[k]=float(z[z>0].double().square().mean())
    assert not self.token.requires_grad
 def dist(self,i,j,split):
    i=i.contiguous().int();j=j.contiguous().int();dst=t.empty(j.shape,device='cuda',dtype=t.float32)
    err=lib.calculate(self.token.data_ptr(),self.token.shape[1],self.obs.data_ptr(),self.f.data_ptr(),self.best[split].data_ptr(),split,i.data_ptr(),j.data_ptr(),j.numel()//i.numel(),j.numel(),dst.data_ptr(),t.cuda.current_stream().cuda_stream)
    assert not err
    return dst
 def sim(self,i,j,split):
    d=self.dist(i,j,split)
    return t.where(d>=0,1-d.square()/self.null[split],-2.).clamp(-2,1)
def trials(e,index=False):
    # A and C are two neighbours at the same randomly sampled physical density.
    q=e.q;a,c=e.ac.T
    r=e.sim(q,e.ac,H);z=e.sim(q,e.ac,A);f=e.g[q]
    p=projection(e.x,e.g,q)
    local=e.sim(q,f,A)
    # Only the training camera subset may excite a presynaptic cell.
    ia=e.sim(a,f,A);ic=e.sim(c,f,A)
    eligible=((e.x[f]-e.x[a,None]).square().sum(-1)<(e.x[q]-e.x[a]).square().sum(-1)[:,None])&(ia>ic)
    valid=(r[:,0]!=r[:,1])&(z.min(1).values>-2)&(r.min(1).values>-2)
    y=(r[:,0]>r[:,1]).float()
    rng=t.Generator(device='cuda').manual_seed(3501)
    lag=t.randint(0,7,ia.shape,generator=rng,device='cuda')
    eligible&=t.rand(ia.shape,generator=rng,device='cuda')<.75
    keep=eligible.any(1)&valid
    lag[~eligible]=8
    lag-=lag.min(1).values[:,None]
    j=t.arange(len(q),device='cuda')
    if index:return t.where(keep)[0]
    return tuple(d[keep].double()for d in [z[:,0],z[:,1],local,p,ia,ic,lag,eligible,y,j%5])
names=['b','beta_pair','beta_seed','G','rho','w_edge','w_send']
def terms(v,d,flat=False):
    a,c,local,projection,ia,ic,lag,eligible,y,_=d
    b,p,f,G,rho,w,h=v
    # Continuous nonnegative directional support and seed-dependent release.
    u=t.sigmoid(w*local)
    x=(u.mean(-1,keepdim=True) if flat else t.bmm(projection,u.unsqueeze(-1)).squeeze(-1))
    m=(eligible*rho.pow(lag.clamp_min(0))*x*t.sigmoid(h*ia)).sum(1)
    B=b+p*(a-c)+f*a
    return B+G*m/(1.+m)
def fit(d,ab):
    tr,va=[tuple(v[i].contiguous()for v in d)for i in (d[-1]!=0,d[-1]==0)]
    y=tr[-2];wt=t.where(y>0,.5/y.mean(),.5/(1-y.mean()))
    def loss(x):
        v=t.tensor(x,device='cuda',dtype=t.float64,requires_grad=True)
        z=terms(v,tr,ab=='FlatFit')
        err=(wt*(t.nn.functional.softplus(z)-y*z)).mean()
        if ab!='NoRank':
            a,c=tr[:2]
            gap=(a-c)*(2*y-1)
            # Auxiliary pair-ranking losses constrain both send & local direction weights.
            err=err+t.nn.functional.softplus(-v[5]*gap).mean()+t.nn.functional.softplus(-v[6]*gap).mean()
        err=err+.5*v[[1,2,3,5,6]].square().sum()/len(y)
        err.backward()
        return float(err.detach()),cpu(v.grad)
    init=np.array([-1.,1.,1.,2.,.6,2.,2.])
    bounds=[(None,None)]+[(0,None)]*3+[(.0001,.9999)]+[(0,None)]*2
    if ab=='InstantFit':bounds[4]=(.0001,.0001)
    if ab=='BiasFit':bounds[3]=(0,0)
    g0=loss(init)[1]
    err=max(abs((loss(init+d)[0]-loss(init-d)[0])/2e-5-f) for d,f in zip(np.eye(7)*1e-5,g0))
    assert err<1e-6
    o=minimize(loss,init,method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':350,'gtol':1.e-8,'ftol':1.e-11,'maxls':50})
    assert o.success,o
    v=gpu(o.x);test=terms(v,va,ab=='FlatFit');answer=va[-2]
    return dict(parameters=dict(zip(names,o.x.tolist())),loss=float(o.fun),steps=int(o.nit),start_grad=g0.tolist(),grad_error=float(err),train=len(y),held=len(answer),accuracy=float(((test>=0)==answer.bool()).float().mean()),p=float(y.mean()))
def train(s):
    tic=time.perf_counter()
    e=Input(s);d=trials(e)
    info=dict(source=e.lock,energy=e.null,inputs=check_inputs(s),training={})
    for arm in ('Joint','NoRank','BiasFit','InstantFit','FlatFit'):
        r=fit(d,arm);info['training'][arm]=r
        print(s,arm,r['train'],round(r['accuracy'],3),np.round(list(r['parameters'].values()),3),flush=True)
    info['seconds']=time.perf_counter()-tic
    save(L/f'metrics/fit/{s}.json',info)
if __name__=='__main__':
    t.cuda.set_per_process_memory_fraction(.20)
    for s in sys.argv[1:]or SCENES:train(s);t.cuda.empty_cache()
