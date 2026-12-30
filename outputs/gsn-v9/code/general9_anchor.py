"""Robust alternative to V8's Gaussian camera competition.
Same three hypotheses and the same held-out receiver at every location.
"""
from general9 import *
class Anchor9(fast8.Anchor):
    def __init__(self,z,tag):
        super().__init__(z,neutral(),True)
        self.tag=tag
    def fast(self,seeds):
        s=self.z.f
        x,g,labels,col=self.inputs(seeds,False)
        i,v=np.divmod(g,15)
        valid=(x[:,14]>0)&(s.mass[col]>x[:,0]*(s.c[:,seeds].T[i,v]/255.))
        x,i,v,labels,col=[h[valid]for h in (x,i,v,labels,col)]
        k=np.sqrt(2.*s.rank)
        def score(var,err):
            if self.tag in ('T','H'):
                # A shared inverse-gamma prior on unknown dispersion gives
                # Student-t evidence with one degree of freedom (Cauchy).
                return -.5*(k*var+(k+1.)*np.log1p(k*err))+np.log(.5)
            return -.5*k*(var+err)+np.log(.5)
        var=x[:,12].astype('f8')
        logp=score(var,x[:,11]*np.exp(-var))
        joint=logp+np.log(s.quality[col]*np.expm1(x[:,14].astype('f8')))
        g=i*15+v;unique=np.full(len(seeds)*15,-np.inf)
        np.maximum.at(unique,g,joint)
        ix=np.flatnonzero(joint==unique[g])
        keep=ix[np.r_[True,np.diff(g[ix])!=0]]if len(ix)else ix
        winner=np.ascontiguousarray(s.winner[:,seeds].T,'u4')
        r=(i[keep],v[keep]);winner[r]=labels[keep]
        ll=np.full(winner.shape,-np.inf);ll[r]=logp[keep]
        null=score(np.log(s.variance),np.square(s.f[seeds]-s.background).sum(1)/s.variance)
        # The event is support in the current camera, not which single
        # camera explains the entire seed best. Null is identical across views.
        denom=ll if self.tag in ('D','H') else ll.max(1,keepdims=True)
        alpha=np.exp(ll-np.logaddexp(denom,null[:,None]))
        alpha*=(s.c[:,seeds].T/255.)*s.quality[s.offset[None,:]+winner]
        if self.tag in ("E","F"):
            direct=np.exp(ll-np.logaddexp(ll,null[:,None]))
            direct*=(s.c[:,seeds].T/255.)*s.quality[s.offset[None,:]+winner]
            def normalize(a):
                return a/a.sum(1,keepdims=True).clip(1.e-12)
            a,b=normalize(alpha),normalize(direct)
            # Effective camera count is the inverse Simpson concentration.
            # Recover only the fraction of observations lost to competition.
            if self.tag=="E":mix=1-(b*b).sum(1,keepdims=True)/(a*a).sum(1,keepdims=True).clip(1.e-12)
            # Squared Hellinger distance, likewise bounded and symmetric.
            else:mix=1-np.sqrt(a*b).sum(1,keepdims=True)
            alpha+=(direct-alpha)*mix.clip(0.,1.)
        assert np.isfinite(alpha).all()
        return winner,np.ascontiguousarray(alpha,'f4')
