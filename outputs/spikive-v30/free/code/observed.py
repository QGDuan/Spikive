"""Post-seal implementation diagnostic. Do not turn unknown physical rivals into negative stimuli."""
from model30 import Field, t, geometry, ALL

def valid_reference(values,observed):
    # -2 denotes a missing comparison. A measured -1 remains an admissible contact.
    valid=values>-2
    count=valid.sum(-1)
    mean=t.where(valid,values.clamp(-1.,1.),0.).sum(-1)/count.clamp_min(1)
    accept=(count>0)&observed
    if not bool(accept.any()):
        raise RuntimeError("没有有效三维参照")
    population=mean[accept].mean()
    return t.where(accept,mean,population),population,count

class Observed(Field):
    @t.inference_mode()
    def __init__(self,s):
        super().__init__(s)
        e=self.e
        raw=e.sim(self.i,geometry(e),ALL)[:,2:]
        self.wide,self.pop,self.present=valid_reference(raw,e.f>0)
        t.cuda.synchronize()

