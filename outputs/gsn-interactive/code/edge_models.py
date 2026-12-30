"""Can a transferable function of frozen evidence replace explicit instance votes?"""
import numpy as np,torch,sys,json
from pathlib import Path
from torch import nn
from binary import Graph
from fit import Evidence,gates
from regions import PAIRS
from common import ROOT,csvsave
class Splines(nn.Module):
    """One KAN layer, independent degree-one splines with fixed uniform knots."""
    def __init__(self):
        super().__init__()
        self.knots=nn.Parameter(torch.zeros(5,13));self.bias=nn.Parameter(torch.zeros(1))
    def forward(self,x):
        at=x*12
        j=at.long().clamp(0,11)
        y=at-j
        k=torch.arange(5)
        return ((1-y)*self.knots[k,j]+y*self.knots[k,j+1]).sum(1,keepdim=True)+self.bias
def edges(r):
    ev=Evidence(r/'data','ray');z=np.load(ev.dat)
    degree=np.diff(ev.net.row)
    # Dimensionless relative distance using only ray-contact edges, no Euclidean kNN here.
    scale=np.bincount(ev.pre,z['dist'],minlength=len(degree))/np.maximum(degree,1)
    a=z['co']
    x=np.stack([(ev.ff+1)/2,(z['mu']+1)/2,a/(a+4),z['bad']/(a+.01),ev.dist/(scale[ev.pre]+ev.dist+1e-9)],1)
    y=(ev.score('votes')>=.75)
    return ev,torch.from_numpy(x.clip(0.,1.).astype('f4')),torch.tensor(y,dtype=torch.float)[:,None]
def main(base):
    torch.set_num_threads(2)
    torch.manual_seed(24)
    ms=dict(linear=nn.Linear(5,1),kan=Splines(),mlp=nn.Sequential(nn.Linear(5,9),nn.SiLU(),nn.Linear(9,1)))
    train=[]
    for key in ('scan24','scan97'):
        _,x,y=edges(base/'scenes'/key)
        i=torch.randperm(len(x))[:180000]
        train.append((x[i],y[i]))
    x,y=map(torch.cat,zip(*train))
    batches=torch.randint(len(x),(1200,2048))
    for name,m in ms.items():
        opt=torch.optim.Adam(m.parameters(),lr=.025)
        for idx in batches:
            loss=nn.functional.binary_cross_entropy_with_logits(m(x[idx]),y[idx])
            opt.zero_grad();loss.backward();opt.step()
        print(name,loss.item())
        torch.save(m.state_dict(),ROOT/'models'/(name+'.pt'))
    rows=[]
    with torch.no_grad():
        for key in PAIRS:
            r=base/'scenes'/key
            while not (r/'models/features.npz').exists():
                import time
                time.sleep(2)
            ev,x,y=edges(r)
            truth=y.numpy().reshape(-1)>0
            for name,m in ms.items():
                logits=torch.cat([m(part) for part in x.split(50000)])
                p=logits.sigmoid().numpy().reshape(-1)
                sel=p>=.75
                rows.append(dict(scene=key,model=name,params=sum(t.numel() for t in m.parameters()),bce=nn.functional.binary_cross_entropy_with_logits(logits,y).item(),brier=float(np.mean((p-truth)**2)),precision=float(truth[sel].mean()) if sel.any() else 0,recall=float(sel[truth].mean()),opened=int(sel.sum()),teacher=int(truth.sum())))
                Graph.compile(gates(ev.net,sel)).save(r/'models'/('edge_'+name+'.npz'))
            print(key,rows[-1])
            csvsave('edge_transfer.csv',rows)
if __name__=='__main__':main(Path(sys.argv[1]))
