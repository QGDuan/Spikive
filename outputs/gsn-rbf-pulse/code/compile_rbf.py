from candidates import *
from rbf_engine import pack
def pulses(p,theta):
    # FHGS local evidence controls strong vs coincident input, immediately normalized by the receiving threshold.
    return np.where(p>=.75,1.,np.where(p>=.55,(.375+.625*(p-.55))/theta,0.)).astype('f4')
class Circuit:
    def __init__(self,sc):
        self.sc=sc
        z=dict(np.load(CACHE/f'{sc}_edges.npz'))
        vars(self).update(z)
        self.n=len(self.theta)
        self.th=self.theta[self.dst]
        self.tau=self.trust[self.src]
        self.rev=self.trust[self.dst]
        self.strong=np.minimum(self.q,self.qr)
        self.pos=np.minimum(self.hits,self.hitsr)
        self.evidence=np.minimum(self.mass,self.massr)
    def baseline(self):return pulses(self.local,self.th)
    def blend(self,a=.18,rad=False):
        h=self.f if rad else self.h
        pred=self.local+a*self.tau*(h-self.local)
        return pulses(pred,self.th)
    def local_mod(self,a=.18,rad=False):
        h=self.f if rad else self.h
        # Limit shape influence on calibrated local evidence and censor ambiguous bridges
        u=self.tau*(h-.6)
        pred=self.local+a*u
        return pulses(pred,self.th)
    def remote(self,cut=.85,q=.97,support=3):
        v=np.minimum(self.h,self.hr)
        cond=(self.local<0)&(self.strong>=q)&(self.pos>=support)&(v>=cut)&(np.minimum(self.tau,self.rev)>=.5)
        return cond
    def write(self,name,w):
        return pack(OUT/'models'/f'{self.sc}_{name}.bin',self.n,self.src,self.dst,w)
    def formulas(self):
        a=self.local_mod(.12)
        yield 'oldpack',self.baseline()
        yield 'prior',self.blend(.18)
        yield 'radial',self.local_mod(.12,True)
        yield 'direct',a
        yield 'rawfield',pulses(np.where(self.local>=0,self.h,0.),self.th)
        yield 'free',np.where(self.remote(),1.,a)
        yield 'weak',np.where(self.remote(.7,.94,2),.55,a)
        yield 'veto',a*((self.evidence<1.)|(self.strong>=.53))
        yield 'dual',pulses(self.local+.18*self.tau*(self.h-.6)+.18*(np.minimum(self.strong,.9)-.9)*np.minimum(1.,self.evidence),self.th)
if __name__=='__main__':
    for sc in SCENES:
        z=Circuit(sc);print(sc,flush=True)
        for key,w in z.formulas():
            if not sys.argv[1:] or key in sys.argv[1:]:z.write(key,w)
