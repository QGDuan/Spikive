"""One receiver, one layout, one time axis. Different hypotheses constrain different parameters."""
from budget import *
import torch as th
import torch.nn.functional as F
WIDTH=8
VERSIONS=('v0.0','v0.1','v0.2','v0.3')
# Preserve the original packet tags so retained model hashes and signed links stay valid.
TAGS={'v0.0':0,'v0.1':1,'v0.2':3,'v0.3':6}
# b, prior, cos, gain, rho | three W log-odds coefficients | 8 x [input3+b, readout]
SIZE=8+5*WIDTH
def flags(v):
    assert v in VERSIONS
    return dict(joint=v!='v0.0',mlp=v in ('v0.2','v0.3'),context=v=='v0.3',mask=False)
def init(v,receiver=None):
    p=np.zeros(SIZE)
    p[:5]=[-1,2,.5,2,.5] if receiver is None else receiver
    f=flags(v)
    active=np.ones(SIZE,dtype=bool)
    if not f['joint']:active[5:8]=False
    if f['mlp']:
        rng=np.random.default_rng(120121)
        mat=p[8:40].reshape(WIDTH,4)
        mat[:]=rng.normal(size=mat.shape)/np.sqrt(3)
        if not f['context']:mat[:,2]=0;active[10:40:4]=False
    else:active[8:]=False
    return p,active
def load(s):
    ref=read(C/f'refs/{s}.json');r=read(C/f'input/{s}.json')
    path=J/f'physical/{s}.npz';assert h(path)==r['sha']
    with np.load(path) as z:
        assert t.digest(z['q'])==ref['trainSha'] and len(z['q'])==ref['train']
        x=np.column_stack([z['x'][:,1:],z['context'],np.ones(len(z['y']))])
        y=z['y'];bal=np.where(y>0,.5/y.mean(),.5/(1-y.mean()))
        # Pack only causal arrivals. Each receiver has no more than 12 incoming pulses.
        ii=z['i'];start=np.cumsum(np.bincount(ii,minlength=len(y)))-np.bincount(ii,minlength=len(y))
        jj=np.arange(len(ii))-start[ii]
        width=12;assert jj.max()<width
        e=np.zeros((len(y),width,4))
        e[ii,jj]=np.column_stack([z['e'],2*z['sh']-1,2*z['sim']-1,z['age']])
    # Reserve the two unused columns to preserve offsets in the frozen event layout.
    return np.concatenate((x,np.column_stack((y,bal)),np.zeros((len(y),2)),e.reshape(len(y),-1)),axis=1)
def voltage(p,inputs):
    # p is [batch of independent models,48]. No data, gradients or parameters cross models.
    x=inputs[:,:,:4]
    e=inputs[:,:,8:].reshape(*x.shape[:2],12,4)
    r=p[:,5:8].reshape(-1,1,1,3)
    w=e[:,:,:,0]
    delta=r[...,0]+e[...,1]*r[...,1]+e[...,2]*r[...,2]
    active=w/(w+(1-w)*(-delta).exp())
    credit=(active*p[:,None,4:5].pow(e[...,3])).sum(2)
    hidden=(x@p[:,8:40].view(-1,WIDTH,4).transpose(1,2)).tanh()
    b=p[:,0:1]+p[:,1:2]*x[:,:,0]+p[:,2:3]*x[:,:,1]+(hidden*p[:,None,40:]).sum(2)
    return b+p[:,3:4]*credit/(1+credit)
def objective(p,inputs,n):
    u=voltage(p,inputs);target=inputs[:,:,4];bal=inputs[:,:,5]
    base=(F.softplus((1-2*target)*u)*bal).mean(1)
    # Original time12 L2 prior, extended to the W residual and added head.
    return base+.5*(p[:,1:4].square().sum(1)+p[:,5:].square().sum(1))/n
def bounds(v):
    p,g=init(v)
    return [(None,None)]+[(0,None)]*3+[(0,1)]+[(-3,3) if f else (0,0) for f in g[5:8]]+[(None,None) if f else (0,0) for f in g[8:]]
