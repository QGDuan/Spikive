"""Exploratory extension to Scale5. Local winner proposals and relative evidence.
Same sparse relay graph, same temporal window and per-neuron stopping threshold.
"""
import numpy as np
from scale5 import Scale5,ptr

class ScaleRelative(Scale5):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.row=self.d.graph[2:3+self.n];self.edges=self.d.graph[3+self.n:]
        self.view_indices=np.arange(self.k)
    def posterior(self,s):
        # One-hop query-conditioned attention. The seed has one vote. Its
        # neighbors contribute in proportion to synaptic efficacy and semantic
        # agreement. Candidate keys are the winner tokens of these observations.
        edges=self.edges[self.row[s]:self.row[s+1]]
        ids=np.empty(len(edges)+1,'i4');ids[0]=s;ids[1:]=edges>>12
        prior=np.empty(len(ids),'f8');prior[0]=1.
        prior[1:]=(edges&4095)/4095.*np.maximum(0,self.f[ids[1:]]@self.f[s])
        keys=self.winner[:,ids];vis=self.c[:,ids]/255.
        # Pool repeated keys within a view; the first instance suffices.
        support=(keys[:,:,None]==keys[:,None,:])@(vis*prior)[:,:,None]
        support=support[:,:,0];idx=self.offset[:,None]+keys
        q=self.quality[idx];mass=self.mass[idx]
        # Leave out the clicked GS if it is actually part of the proposal.
        in_mask=np.zeros_like(mass)
        for v,(a,b,offset) in enumerate(self.views):
            iv=keys[v].astype('i4')-1
            row=int(a[s]);member=(b[row,iv>>3]>>(7-(iv&7)))&1
            in_mask[v]=member*vis[v,0]
        ok=(support>0)&(q>0)&(mass>in_mask)
        denom=(1.+mass-in_mask)[:,:,None].clip(min=1.)
        mean=(self.sums[idx]-in_mask[:,:,None]*self.f[s])/denom
        variance=(1.-np.square(mean).sum(2)).clip(1.e-6,1.)
        error=np.square(self.f[s]-mean).sum(2)
        ll=-.5*self.rank*(np.log(variance)+error/variance)
        # MAP assignment per independent camera, never multiple votes for
        # correlated prompts from that camera.
        joint=np.where(ok,ll+np.log((q*support).clip(min=1.e-300)),-np.inf)
        r=self.view_indices;j=joint.argmax(1)
        winner=keys[r,j].astype('u4')
        good=ok[r,j]&(vis[:,0]>0)
        score=ll[r,j]
        null=-.5*self.rank*(np.log(self.variance)+np.square(self.f[s]-self.background).sum()/self.variance)
        alpha=np.zeros_like(score)
        if good.any():
            alpha[good]=np.exp(score[good]-np.logaddexp(score[good].max(),null))
        alpha*=vis[:,0]*q[r,j]
        return winner,alpha,mass[r,j],score

    @property
    def views(self):
        import struct
        if not hasattr(self,'_table_views'):
            views=[];b=self.d.buf;off=8
            for _ in range(self.k):
                h,w,l=struct.unpack_from('<III',b,off);off+=12+w
                bits=np.ndarray((h,l),'u1',b,off+2,(l+2,1));off+=h*(l+2)
                loc=np.frombuffer(b,'<u2',self.n,off);off+=3*self.n
                views.append((loc,bits,off))
            self._table_views=views
        return self._table_views

    def click(self,seed,base=None,direct=False):
        if seed==-1:
            self.last={}
            return {k:np.empty(0,'i4') for k in (['relative','uncoupled'] if direct else ['relative'])}
        if not isinstance(seed,(int,np.integer)) or not 0<=seed<self.n:raise ValueError('invalid seed')
        if base is None:base=self.d.click(seed,'guarded')[0]
        base=np.ascontiguousarray(base,'i4')
        if base.ndim!=1 or not len(base) or base[0]!=seed or base.max()>=self.n or base.min()<0:
            raise ValueError('invalid base mask')
        label,alpha,mass,ll=self.posterior(seed)
        # Kish effective number of cameras governs fractional confidence in the
        # receiver. Absolute quality is retained in the subsequent comparison.
        n0=float(alpha.sum());n_eff=n0*n0/max(float(alpha@alpha),1e-300)
        strengths=(alpha*(n_eff/max(n0,1e-100))/255.).astype('f4')
        info=np.zeros(4,'u8')
        self.counter+=1
        if self.counter>=2**32:self.cells.fill(0);self.counter=1
        n=self.native.spread5(self.d.buf,ptr(label),ptr(strengths),ptr(self.d.remote),
                             ptr(self.window),ptr(self.cells),seed,self.counter,
                             ptr(self.scratch),ptr(info),ptr(self.cut),ptr(self.direct) if direct else None)
        candidate=self.scratch[:n].copy()
        bscore=self._measure(base,label,alpha,mass)
        cscore=self._measure(candidate,label,alpha,mass)
        b=min(max(bscore,1e-10),1-1e-10);c=min(max(cscore,1e-10),1-1e-10)
        bits=float(n0*(c*np.log2(c/b)+(1-c)*np.log2((1-c)/(1-b)))) if c>b else 0.
        selected=bits>1.
        self.last=dict(route='conditional' if selected else 'base',rank=self.rank,
                       usable=int(np.count_nonzero(alpha)),effective=n0,kish=n_eff,
                       top_view=int(alpha.argmax()) if n0 else -1,
                       top_support=float(mass[alpha.argmax()]) if n0 else 0.,
                       base_n=len(base),candidate_n=int(n),base_score=bscore,candidate_score=cscore,bits=bits,
                       waves=int(info[0]),reads=int(info[1]),refused=int(info[2]))
        z={'relative':candidate if selected else base}
        if direct:z['uncoupled']=self.direct[:int(info[3])].copy()
        return z
