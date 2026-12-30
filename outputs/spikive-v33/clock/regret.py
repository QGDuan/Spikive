"""Learn a first-stopping policy by predicting future gain on independent currents.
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
    # A teacher can observe the whole future of the held-camera current sequence. At inference
    # the student sees only the present and past. Scale advantage by remaining variation.
    def advantage(y):
        variation=np.cumsum(np.abs(np.diff(y))[::-1])[::-1]
        ahead=np.maximum.accumulate(y[:0:-1])[::-1]
        return np.r_[(y[:-1]-ahead)/variation.clip(1.e-7),0.]
    target=t.Tensor(np.concatenate([advantage(y)for _,y in sample])).clamp(-1,1)
    opt=t.optim.AdamW(net.parameters(),lr=.005,weight_decay=.02)
    weight=(~terminal).float()/(sizes-1).float()
    for epoch in range(85):
        opt.zero_grad()
        logits=net(vals,epoch>=55)
        loss=((F.softplus(logits)-.5*(target+1)*logits)*weight).sum()/n
        loss.backward();opt.step()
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

