"""Learn a first-stopping policy by maximizing expected independent current support.
All 3D firing traces are fixed. Stop gradients update a shared policy, not the W/B replay."""
from rates import *
import torch.nn.functional as F
class Halt(nn.Module):
 def __init__(self,d):
    super().__init__()
    self.a=nn.Linear(d,32);self.b=nn.Linear(32,16);self.out=nn.Linear(16,1)
 def forward(self,x,digital=True):
    return self.out(pulse(self.b(pulse(self.a(x),digital)),digital)).squeeze(-1)
class Policy:
 def __init__(self,cfg):
    self.mu=t.Tensor(cfg['mu']);self.sd=t.Tensor(cfg['sd'])
    self.net=Halt(len(self.mu));self.net.load_state_dict({k:t.Tensor(v)for k,v in cfg['net'].items()})
    self.net.eval()
 @t.inference_mode()
 def decision(self,trace):
    h=self.net(((t.as_tensor(trace,dtype=t.float32)-self.mu)/self.sd).clip(-3,3)).numpy()
    # If the front falls silent, the trajectory is already terminal. No hand deadline.
    at=np.flatnonzero(h>=0)
    pos=int(at[0]) if len(at) else len(h)-1
    return pos,float(h[pos])
def fit(cases,keep):
    # Form ragged batches. Each position sees only the current and previous spikes.
    t.manual_seed(33900)
    sample=[(x,y)for ok,(_,x,y)in zip(keep,cases)if ok and len(y)>1 and y.max()>0]
    X=np.vstack([x for x,y in sample]);mu=X.mean(0);sd=X.std(0).clip(1.e-5)
    vals=t.Tensor(((X-mu)/sd).clip(-3,3));y=t.Tensor(np.concatenate([y for x,y in sample]))
    lengths=t.LongTensor([len(z)for x,z in sample]);ends=lengths.cumsum(0)-1
    sizes=lengths.repeat_interleave(lengths);starts=(ends-lengths+1).repeat_interleave(lengths)
    idx=t.arange(len(X));terminal=idx==ends.repeat_interleave(lengths)
    n=len(sample);net=Halt(vals.shape[1])
    # Low initial hazard avoids starving late ticks of gradient. This bias is trained thereafter.
    net.out.bias.data.fill_(-float(np.log(float(lengths.float().mean()))))
    opt=t.optim.AdamW(net.parameters(),lr=.008,weight_decay=.02)
    # Backward return of the current stochastic policy gives the unbiased logit gradient.
    # A detached constant baseline per trajectory does not change its expected reward.
    for epoch in range(130):
        opt.zero_grad()
        logits=net(vals,epoch>=90)
        with t.no_grad():
            prob=logits.sigmoid().double();prob[terminal]=1.
            logcontinue=-F.softplus(logits.double());logcontinue[terminal]=0
            exclusive=logcontinue.cumsum(0)-logcontinue
            alive=(exclusive-exclusive[starts]).exp()
            mass=alive*prob
            # Relative-to-terminal baseline keeps late increments numerically stable.
            reward=y.double()-y[ends.repeat_interleave(lengths)].double()
            accum=(mass*reward).cumsum(0)
            tail=accum[ends.repeat_interleave(lengths)]-accum
            gradient=(tail*prob-mass*reward*(1.-prob))/n
            if epoch in (0,129):assert abs(float(mass.sum())-n)<1.e-5
        logits.backward(gradient.float());opt.step()
    return dict(mu=mu.tolist(),sd=sd.tolist(),net={k:v.detach().tolist()for k,v in net.state_dict().items()})
def evaluate():
 sys.addaudithook(sealed);t.set_num_threads(1)
 cases=[]
 for f in sorted((T33/'clock/data').glob('*.npz')):
    with np.load(f)as z:
        cut=z['length'].cumsum()[:-1]
        cases.extend([(split(f.stem),x,y)for x,y in zip(np.split(z['x'],cut),np.split(z['y'],cut))])
 assert len(cases)==2688
 groups=sorted(set(s for s,x,y in cases));folds=np.asarray([groups.index(s)%5 for s,x,y in cases])
 results=[]
 for j in range(5):
    p=Policy(fit(cases,folds!=j))
    for idx in np.flatnonzero(folds==j):
        s,x,y=cases[idx];k,_=p.decision(x)
        assert k==p.decision(x[:k+1])[0]
        results.append((float(y[-1]),float(y[k]),float(y.max()),k<len(y)-1,k,len(y)-1))
    print(j,len(results),np.mean(results,axis=0),flush=True)
 cfg=fit(cases,folds>=0)
 save(T33/'clock/stop.json',cfg)
 save(T33/'clock/cv.json',dict(n=len(cases),groups=groups,columns=['terminal','stopped','best','early','tick','last'],mean=np.mean(results,axis=0).tolist()))
if __name__=='__main__':evaluate()

