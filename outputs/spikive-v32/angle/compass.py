"""Angular radius of the frozen response in the native grid. No thresholded target."""
from dendrite import *
LAWS=('contrast','radius','peak','local','mid','consistency')
@t.no_grad()
def apertures(e):
    base=scales(e).reshape(15,4096)
    x=t.arange(4096,device='cuda',dtype=t.int32)
    r=(x[:,None]%64-x%64).abs().maximum((x[:,None]//64-x//64).abs())
    # Also compute an origin-localized second moment by a scale-free inverse-range kernel.
    decay=t.where(r>0,r.float().reciprocal(),0.)
    mid=((r>2)&(r<=16)).float()
    decay/=decay.sum(1,keepdim=True);mid/=mid.sum(1,keepdim=True)
    pool=[]
    for tab in e.tab:
        # Exclude the trivial self-response. No weak-response threshold beyond the excitatory half-wave.
        u=tab.relu().square()
        u.diagonal().zero_()
        radius=.5*u.mean(1).clamp_min(1.e-12).log()
        peak=.5*u.square().mean(1).clamp_min(1.e-12).log()
        near=.5*(decay*u).sum(1).clamp_min(1.e-12).log()
        ring=.5*(mid*u).sum(1).clamp_min(1.e-12).log()
        extent=t.stack((radius,peak,near,ring),dim=1)
        pool.append(extent-extent.mean(0))
    return t.cat([base.reshape(-1,1),t.cat(pool)],1)
class Angular(Integrator):
    def query(self,seed):
        d=super().query(seed)
        v=samples(self.e,self.R,self.i[seed:seed+1],self.sub)[0]
        d['angles']=t.cat((v[0:1],v[1:]*self.sd,(v[1:2]-v[3:4])*self.sd))
        d['span']=d['angles'][self.channel]
        return d
    channel=0
    def respond(self,seed,m,weights,dst):
        self.channel=LAWS.index(m.get('angle','contrast'))
        out,d=super().respond(seed,m,weights,dst)
        self.channel=0
        return out,d
class ModelC(Net):
    @t.inference_mode()
    def __init__(self,s,config):
        self.s=s;self.e=e=scene(s);self.n=e.n
        if config['source']!=e.lock:raise ValueError('V43 inputs changed')
        self.ctx=Angular(e,apertures(e),ALL)
        self.models=config['models'];self.present=self.ctx.present
        self.dst=cpu(e.g);self.x=cpu(e.x);self.weights={};self.detail={}
        self.prepare('V32')
        t.cuda.synchronize()

