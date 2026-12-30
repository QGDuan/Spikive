"""A camera-relative inhibitory receptive field. No mask, pixel labels, depth threshold or radius parameter."""
from compass import *
keys=keys+['scope']
class Receptive(Angular):
    def query(self,seed):
        d=super().query(seed)
        # The projection is already stored in the 64 x 64 native lattice.
        grid=t.arange(4096,device='cuda',dtype=t.int32)[None,:]
        z=self.e.obs[seed].view(15,1)
        valid=(z>=0)&(self.cams.view(-1,1)!=0)
        j=z&4095
        sq=((j%64-grid%64)**2+(j//64-grid//64)**2).float()
        resp=self.e.tab.view(-1,4096)[z[:,0].clamp_min(0)].relu().pow(4)
        resp=t.where(sq>0,resp,0.)
        norm=resp.sum(1,keepdim=True)
        L=sq.log1p()
        radius=(resp*L).sum(1,keepdim=True)/norm.clamp_min(1.e-12)
        ring=t.tanh(.5*(radius-L))
        table=t.where(valid&(norm>0),ring,0.).reshape(-1)
        obs=self.e.obs
        ok=(obs>=0)&valid[:,0]
        rin=t.where(ok,table[obs.clamp_min(0)],0.).sum(1)/ok.sum(1).clamp_min(1)
        d['scope']=rin
        return d
    def respond(self,seed,m,weights,dst):
        self.channel=LAWS.index(m.get('angle','contrast'))
        try:d=self.query(seed)
        finally:self.channel=0
        surf=contrast(self.surface,self.surface[seed],d['cross'],m.get('law','linear'))
        b=current(d['x'],d['c'],d['z'],m)+m['crossB']*d['cross']+m['span']*d['span']+m['surface']*surf
        b=b+m['scope']*fieldterm(d['scope'],d['cross'],m.get('kind','signed'))
        b[~self.visible]=-1000.
        observed=bool(self.visible[seed])
        if not observed:b.fill_(-1000.)
        a=cpu(t.sigmoid(m['emit']*d['x']))
        out=fire(seed,dst,weights,cpu(b),a,m['G'],m['rho'],m['launch'])
        out.update(rho=float(m['rho']),release=float(a[seed]),scale_z=float(d['z']/self.sd) if observed else 0.,observed=observed)
        return out,d
def fieldterm(q,s,kind):
    if kind=='signed':return q
    if kind=='surround':return q.clamp_max(0)
    if kind=='paired':return q.clamp_max(0)*(1-s.clamp_min(0))
    raise KeyError(kind)
class RModel(ModelC):
    def __init__(self,s,config):
        super().__init__(s,config)
        self.ctx.__class__=Receptive
