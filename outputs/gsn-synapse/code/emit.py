"""Inference from centers and per-source SH coefficients only."""
from harmonic import *
import time
class Emitter:
    def __init__(self,name,sweep=False):
        self.name=name
        x=np.load(OLD/'models'/f'{name}.npz')['xyz']
        self.x=torch.as_tensor(x,device='cuda')
        model='sweep' if sweep else 'sh'
        self.state={k:torch.tensor(a,device='cuda',dtype=torch.float32) for k,a in np.load(ROOT/'models'/f'{name}_{model}.npz').items()}
    def signals(self,s,k='L2'):
        x=self.x
        if s<0 or s>=len(x):raise IndexError('seed outside model')
        v=x-x[s]
        r=v.norm(dim=1)
        L=2 if k=='angle' else int(k[1])
        y=sh(unit(v),L)
        z=self.state[k][s]
        if k=='angle':out=y@z
        else:
            d=r/self.state['r'][s,0]
            band=(d>.35).int()+(d>.7).int()+(d>1.).int()
            out=torch.where(d<=1.5,(y*z[band]).sum(1),0.)
        out[s]=1.
        return out
    def query(self,s,k='L2'):
        return (self.signals(s,k)>=.5).nonzero().ravel().int().cpu().numpy() if s>=0 else np.empty(0,'i4')
if __name__=='__main__':
    import sys
    name,s=sys.argv[1],int(sys.argv[2])
    model=Emitter(name)
    ids=model.query(s)
    print('GS',s,'selected',len(ids),'radius',float(model.state['r'][s,0]))
    if len(sys.argv)>3:np.save(sys.argv[3],ids)
