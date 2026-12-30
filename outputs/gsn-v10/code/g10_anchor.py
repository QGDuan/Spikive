"""Calibrate cross-camera evidence while preserving the within-camera seed-prompt likelihood."""
from g10 import *
class Calibrated(fast8.Anchor):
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
        var=x[:,12].astype('f8')
        logp=-.5*k*(var+x[:,11]*np.exp(-var))+np.log(.5)
        joint=logp+np.log(s.quality[col]*np.expm1(x[:,14].astype('f8')))
        g=i*15+v;unique=np.full(len(seeds)*15,-np.inf)
        np.maximum.at(unique,g,joint)
        ix=np.flatnonzero(joint==unique[g])
        keep=ix[np.r_[True,np.diff(g[ix])!=0]]if len(ix)else ix
        winner=np.ascontiguousarray(s.winner[:,seeds].T,'u4')
        r=(i[keep],v[keep]);winner[r]=labels[keep]
        ll=np.full(winner.shape,-np.inf);ll[r]=logp[keep]
        null=(-.5*k*(np.log(s.variance)+np.square(s.f[seeds]-s.background).sum(1)/s.variance)+np.log(.5))[:,None]
        top=ll.max(1,keepdims=True)
        if self.tag in ('A','CA'):
            # A single camera can overstate one tiny, low-variance surface patch.
            # Compare the best feature vote to peer support for each apparent area.
            w=(s.c[:,seeds].T/255.)*s.quality[s.offset[None,:]+winner]*np.isfinite(ll)
            mass=s.mass[s.offset[None,:]+winner]
            low=np.minimum(mass[:,:,None],mass[:,None,:])
            high=np.maximum(mass[:,:,None],mass[:,None,:])
            area=low/np.maximum(1.e-12,high)
            # Include only OTHER cameras; normalize by the strongest peer consensus.
            area[:,np.arange(15),np.arange(15)]=0
            support=(area*w[:,None,:]).sum(2)
            arg=ll.argmax(1)
            ratio=support[np.arange(len(ll)),arg]/np.maximum(1.e-12,support.max(1))
            second=np.partition(ll,-2,axis=1)[:,-2,None]
            top0=np.where(np.isfinite(top),top,0)
            gap=top0-np.where(np.isfinite(second),second,top0)
            correction=(1-ratio[:,None])*gap
            if self.tag=='CA':
                # Scale the correction by the Hellinger affinity of aggregate peer evidence
                # to the strongest single camera. Weakly supported peers cannot override it.
                evidence=w*np.exp(ll-top0)
                strongest=evidence[np.arange(len(ll)),arg,None]
                rest=np.maximum(0,evidence.sum(1,keepdims=True)-strongest)
                correction*=np.sqrt(np.minimum(1.,rest/np.maximum(1.e-12,strongest)))
            denom=top-correction
            alpha=np.exp(np.minimum(0,ll-np.logaddexp(denom,null)))
        elif self.tag=='T':
            # Winsorize a single outlying log evidence only when a second ray supports the seed.
            second=np.partition(ll,-2,axis=1)[:,-2,None]
            ratio=np.where(np.isfinite(second),second,top)
            alpha=np.exp(np.minimum(0,ll-np.logaddexp(ratio,null)))
        elif self.tag=='D':
            # Posterior foreground, independently per camera.
            alpha=np.exp(ll-np.logaddexp(ll,null))
        elif self.tag=='Y':
            # Per-effective-channel geometric mean of likelihood ratios. Keep null odds.
            best=np.exp(top-np.logaddexp(top,null))
            alpha=best*np.exp((ll-np.where(np.isfinite(top),top,0))/k)
        elif self.tag=='M':
            # Per-camera object evidence; marginalize apparent proposal area, with the
            # smaller/larger area ratio bounding overlap after size normalization.
            vis=s.c[:,seeds].T/255.
            mass=s.mass[s.offset[None,:]+winner]
            maxmass=np.maximum(mass[:,:,None],mass[:,None,:])
            overlap=np.minimum(mass[:,:,None],mass[:,None,:])/np.maximum(maxmass,1.e-12)
            support=vis*np.exp(ll-np.logaddexp(ll,null))
            c=(overlap*support[:,None,:]).sum(2)
            alpha=np.exp(ll-np.logaddexp(ll,null))*c/np.maximum(c.max(1,keepdims=True),1.e-12)
        else:raise ValueError(self.tag)
        alpha*=(s.c[:,seeds].T/255.)*s.quality[s.offset[None,:]+winner]
        assert np.isfinite(alpha).all()
        return winner,np.ascontiguousarray(alpha,'f4')
