from compile_rbf import *
class Profiles(Circuit):
    def write(self,name,w):
        return pack(OUT/'models'/f'{self.sc}_{name}.bin',self.n,self.src,self.dst,w,exact=True)
    def local_w(self,kind='direction'):
        p=self.local
        h=self.h
        tau=self.tau
        if kind=='radial':
            v=np.load(OUT/'metrics'/f'{self.sc}_holdout.npy').astype('f4')
            tau=(v[:,4]/(v[:,5]+2))[self.src];h=self.f
        # No promotion of weak -> strong. Trust-weighted angular modulation
        # of the weak postsynaptic current, keeping the same contact topology.
        d=pulses(p,self.th)
        return np.where((d>0)&(d<1),np.clip(d+.10*tau*(h-.65),.34,.94),d)
    def links(self,cut,support=.72):
        return (self.local<0)&(self.strong>=.90)&(self.pos>=2)&(np.minimum(self.h,self.hr)>=cut)&(np.minimum(self.tau,self.rev)>=support)
    def local_profiles(self):
        w=self.local_w()
        yield 'shape',w
        yield 'rad',self.local_w('radial')
        yield 'cofire',np.where(self.links(.55,.60),.54,w)
        yield 'sparse',np.where(self.links(.70,.70),.54,w)
        yield 'guard',np.where(self.links(.55,.60),.45,w)
        yield 'reach',np.where(self.links(.65,.75),1.,w)
        yield 'low',np.where(self.links(.60,.50),.54,w)
        yield 'checkdir',np.where((self.local>=.55)&(self.strong<.35)&(self.evidence>=1),0.,w)
    def contextual(self,kind='both'):
        # Directed relay profile. Use locally measured support if the angular fit is unreliable.
        if kind=='iso':
            v=np.load(OUT/'metrics'/f'{self.sc}_holdout.npy').astype('f4')
            tau=(v[:,4]/(v[:,5]+2))[self.src];h=self.f
        else:tau=self.tau;h=self.h
        if kind=='none':tau=0.
        f=(self.q*self.mass+.25)/(self.mass+.5)
        prior=np.maximum(f,self.local)
        beta=.44*tau
        post=prior*(1-beta)+beta*h
        w=pulses(post+.10,self.th)
        return w
    def experiments(self):
        yield from self.local_profiles()
        yield 'wide',self.contextual()
        yield 'wzero',self.contextual('none')
        yield 'wrad',self.contextual('iso')
if __name__=='__main__':
    for sc in SCENES:
        z=Profiles(sc);print(sc,flush=True)
        for k,w in z.experiments():
            if not sys.argv[1:] or k in sys.argv[1:]:z.write(k,w)
