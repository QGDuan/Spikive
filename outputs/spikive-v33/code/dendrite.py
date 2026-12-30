"""Rectify a feature contrast as a conditional inhibitory current. No positive drive from local smoothness."""
import neuron as n
from neuron import *
def contrast(local,seed,agreement,law):
    if law=='linear':return local
    if law=='negative':return local.clamp_max(0.)
    if law=='relative':return (local-seed).clamp_max(0.)
    if law=='lower':return (local-seed.clamp_max(0.)).clamp_max(0.)
    if law=='conditional':return local.clamp_max(0.)*(1-agreement.clamp_min(0.))
    if law=='paired':return local.clamp_max(0.)*(-agreement).clamp_min(0.)
    if law=='discord':return local.clamp_max(0.)*((1.-agreement)*.5)
    if law=='adaptive':return (local-seed.clamp_max(0.)).clamp_max(0.)*((1.-agreement)*.5)
    raise ValueError(law)
class Integrator(Evidence):
 def respond(self,seed,m,weights,dst):
    d=self.query(seed)
    surf=contrast(self.surface,self.surface[seed],d['cross'],m.get('law','linear'))
    b=current(d['x'],d['c'],d['z'],m)+m['crossB']*d['cross']+m['span']*d['span']+m['surface']*surf
    b[~self.visible]=-1000.
    observed=bool(self.visible[seed])
    if not observed:b.fill_(-1000.)
    a=cpu(t.sigmoid(m['emit']*d['x']))
    out=fire(seed,dst,weights,cpu(b),a,m['G'],m['rho'],m['launch'])
    out.update(rho=float(m['rho']),release=float(a[seed]),scale_z=float(d['z']/self.sd) if observed else 0.,observed=observed)
    return out,d
class Both(Net):
 def __init__(self,s,config):
    super().__init__(s,config)
    self.ctx.__class__=Integrator
