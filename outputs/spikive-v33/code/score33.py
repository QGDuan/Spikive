"""Spike-based dynamic readout for the V33S confirmation. No manufactured scale labels.
The quality target is a normalized 3D dot product with held-camera positive currents squared."""
from current33 import *
import torch.nn as nn
import torch._dynamo
HIDDEN=32
STEPS=16
def split(s):return {'d_dtu_24':'scan24','d_room':'living','room':'living','lounge':'living'}.get(s,s.removeprefix('d_').lower())
def inputs(stats,cues):
    # query conditioned on native measurements, three fields on actual propagated spikes
    q=[stats[k] for k in features]
    p=[[stats[n+'_'+k] for k in segment]+list(g[1:])+[np.log1p(g[0])] for n,g in zip(names,cues)]
    return np.asarray(q,np.float32),np.asarray(p,np.float32)
def pulse(x,digital):
    v=x.relu()
    if not digital:return v
    gain=v.amax(-1,keepdim=True).clamp_min(1.e-8)
    spikes=t.floor(STEPS*(v/gain)+.5).clamp_(0,STEPS)
    return v+(gain*(spikes/STEPS)-v).detach()
class Score(nn.Module):
 def __init__(self):
    super().__init__()
    self.address=nn.Linear(len(features),32)
    self.hidden=nn.Linear(32,32)
    self.synapse=nn.Linear(32,32)
    self.receptive=nn.Linear(len(segment)+5,32)
    self.calibration=nn.Linear(32,1)
 def forward(self,a,b,digital=True):
    q=pulse(self.address(a),digital)
    h=pulse(self.hidden(q),digital)
    W=self.synapse(h)
    v=pulse(self.receptive(b),digital)
    z=(v*W[:,None,:]).sum(-1)/np.sqrt(32)+self.calibration(v).squeeze(-1)
    return z-z.mean(1,keepdim=True)
class Auto:
 def __init__(self,config):
    self.net=Score();self.net.load_state_dict({k:t.Tensor(v)for k,v in config['state'].items()});self.net.eval()
    self.mean,self.sd=[list(map(t.Tensor,config[k]))for k in ('location','spread')]
 @t.inference_mode()
 def rate(self,q,p,digital=True):
    a,b=[((t.as_tensor(x).float()-m)/s).clip(-3.,3.)for x,m,s in zip((q,p),self.mean,self.sd)]
    current=np.asarray(p)[:,:,-3]
    return .5*self.net(a,b,digital).numpy()+current-current.mean(1,keepdims=True)
 def choose(self,d,cues,digital=True):
    q,p=inputs(d,cues)
    h=self.rate(q[None],p[None],digital)[0]
    return int(h.argmax()),h.tolist()
def trainmodel(X,Y,keep):
    t.manual_seed(33051);m=Score();opt=t.optim.AdamW(m.parameters(),lr=.005,weight_decay=.04)
    av=[a[keep].mean(0 if a.ndim==2 else (0,1))for a in X]
    sig=[a[keep].std(0 if a.ndim==2 else(0,1)).clip(1e-6) for a in X]
    q,p=[t.Tensor(((x[keep]-a)/b).clip(-3.,3.))for x,a,b in zip(X,av,sig)]
    current=X[1][keep,:,-3]
    y=t.Tensor(Y[keep]-current+current.mean(1,keepdims=True))
    for i in range(64):
        opt.zero_grad()
        gap=m(q,p,i>=40)-y
        loss=gap.square().mean()
        loss.backward();opt.step()
    return dict(state={k:v.detach().cpu().tolist()for k,v in m.state_dict().items()},location=[v.tolist()for v in av],spread=[v.tolist()for v in sig],steps=STEPS)
def fit():
    sys.addaudithook(train_guard);t.set_num_threads(1)
    files=sorted((T/'supplement/data').glob('*.json'));assert len(files)==28
    d=[(f.stem,r)for f in files for r in read(f) if np.asarray(r['y'])[2,0]>0]
    groups=[split(s) for s,_ in d]
    folds=np.asarray([sorted(set(groups)).index(k)%5 for k in groups])
    X=[np.stack(z)for z in zip(*[inputs(r['stats'],r['x'])for s,r in d])]
    center=lambda x:x-x.mean(1,keepdims=True)
    Y=center(np.stack([np.asarray(r['y'])[:,3]for s,r in d]))
    now=center(np.stack([np.asarray(r['x'])[:,3]for s,r in d]))
    pred=np.zeros_like(Y);cont=pred.copy()
    for j in range(5):
        keep=folds!=j
        ckpt=trainmodel(X,Y,keep)
        net=Auto(ckpt)
        xv=[u[~keep] for u in X]
        pred[~keep]=net.rate(*xv);cont[~keep]=net.rate(*xv,digital=False)
    def compare(x):return dict(rmse=float(np.sqrt(((x-Y)**2).mean())),agreement=float((x.argmax(1)==Y.argmax(1)).mean()),regret=float((Y.max(1)-Y[np.arange(len(Y)),x.argmax(1)]).mean()),choices=np.bincount(x.argmax(1),minlength=3).tolist())
    report=dict(n=len(d),families=sorted(set(groups)),objective='cosine with held-view positive currents squared, seed omitted',raw=compare(now),continuous=compare(cont),spike=compare(pred),match=float((pred.argmax(1)==cont.argmax(1)).mean()))
    print(report)
    save(T/'supplement/score.json',trainmodel(X,Y,folds>=0))
    save(T/'supplement/validation.json',report)
if __name__=='__main__':fit()

