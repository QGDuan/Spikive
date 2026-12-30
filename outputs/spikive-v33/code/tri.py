"""Three nested, causal first-spike populations with a common event stream and distinct adaptation."""
from brain import *
theta=joint+['fine_local','fine_adapt']
names=('part','middle','whole')
class Triple(Circuit):
 def run(self,seed,m,weights,dst,d=None):
    if d is None:d=self.query(seed)
    b=current(d['x'],d['c'],d['z'],m)+m['crossB']*d['cross']+m['span']*d['span']+m['surface']*self.surface.clamp_max(0.)+m['neighbors']*d['near']
    b[~self.visible]=-1000.
    observed=bool(self.visible[seed])
    if not observed:b.fill_(-1000.)
    amp=cpu(t.sigmoid(m['emit']*d['x']))
    raw=cpu(b);debt=cpu(d['debt'])
    whole=fire(seed,dst,weights,raw,amp,m['G'],m['rho'],m['launch'])
    middle=fine(seed,dst,weights,raw-np.float32(m['inhibit'])*debt,amp,m['G'],m['rho'],m['launch'],debt,m['adapt'],whole)
    part=fine(seed,dst,weights,raw-np.float32(m['inhibit']+m['fine_local'])*debt,amp,m['G'],m['rho'],m['launch'],debt,m['adapt']+m['fine_adapt'],middle)
    for o in (whole,middle,part):
        o.update(rho=float(m['rho']),release=float(amp[seed]),scale_z=float(d['z']/self.sd) if observed else 0.,observed=observed)
    return (part,middle,whole),d
class Three(Dual):
 @t.inference_mode()
 def __init__(self,s,cfg):
    super().__init__(s,cfg);self.ctx.__class__=Triple
 @t.inference_mode()
 def branches(self,seed,k,d=None):
    return self.ctx.run(seed,self.models[k],self.prepare(k),self.dst,d)

