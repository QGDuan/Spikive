"""Packed NumPy implementation of ScaleRelative.posterior for a set of seeds.

Repeat the precise per-seed prior and support calculation, then evaluate only
the first occurrence of each active proposal. Multiple incoming neighbors can
name the same proposal in a camera and have identical support by construction.
"""
import numpy as np

def posterior(s,seeds):
    # Inputs have been range-checked. Missing rays are filtered by the caller.
    m=len(seeds);k=s.k
    vis=s.c[:,seeds].T/255.
    label=s.winner[:,seeds].T.astype('u4')
    feat=s.f[seeds]
    packed=[]
    for source in seeds:
        seed=int(source)
        edge=s.edges[s.row[seed]:s.row[seed+1]]
        ids=np.empty(len(edge)+1,'i4');ids[0]=seed;ids[1:]=edge>>12
        prior=np.empty(len(ids),'f8');prior[0]=1.
        prior[1:]=(edge&4095)/4095.*np.maximum(0,s.f[ids[1:]]@s.f[seed])
        keys=s.winner[:,ids]
        support=(keys[:,:,None]==keys[:,None,:])@((s.c[:,ids]/255.)*prior)[:,:,None]
        packed.append((keys.ravel(),support.ravel(),len(ids)))
    keys=np.concatenate([r[0]for r in packed])
    supports=np.concatenate([r[1]for r in packed])
    group=np.repeat(np.arange(m*k),np.repeat([r[2]for r in packed],k))
    # Re-sort by occurrence so ties agree with numpy.argmax on the original keys.
    idx=np.sort(np.unique((group<<16)|keys,return_index=True)[1])
    idx=idx[(supports[idx]>0)&(keys[idx]>0)]
    source,v=np.divmod(group[idx],k)
    view_keys=keys[idx]
    # The proposal dictionary is already encoded as packed bits. Read only
    # the relevant bit of the clicked GS for this candidate and camera.
    member=np.empty(len(idx),'u1')
    for cam,(loc,bits,_) in enumerate(s.views):
        take=np.flatnonzero(v==cam)
        bit=view_keys[take].astype('i4')-1
        member[take]=(bits[loc[seeds[source[take]]],bit>>3]>>(7-(bit&7)))&1
    in_mask=member*vis[source,v]
    columns=s.offset[v]+view_keys
    q=s.quality[columns];mass=s.mass[columns]
    valid=(q>0)&(mass>in_mask)
    mu=(s.sums[columns]-in_mask[:,None]*feat[source])/(1.+mass-in_mask).clip(min=1.)[:,None]
    variance=(1.-np.square(mu).sum(1)).clip(1.e-6,1.)
    error=np.square(feat[source]-mu).sum(1)
    ll=-.5*s.rank*(np.log(variance)+error/variance)
    joint=np.where(valid,ll+np.log((q*supports[idx]).clip(min=1.e-300)),-np.inf)
    best=np.full(m*k,-np.inf)
    np.maximum.at(best,group[idx],joint)
    high=np.flatnonzero(valid&(joint==best[group[idx]]))
    first=high[np.r_[True,np.diff(group[idx[high]])!=0]] if len(high) else high
    sel=(source[first],v[first])
    label[sel]=view_keys[first]
    col=s.offset[None,:]+label.astype('i4')
    score=np.full((m,k),-np.inf)
    score[sel]=ll[first]
    score[vis<=0]=-np.inf
    null=-.5*s.rank*(np.log(s.variance)+np.square(feat-s.background).sum(1)/s.variance)
    alpha=np.exp(score-np.logaddexp(score.max(1),null)[:,None])
    alpha*=vis*s.quality[col]
    return label,alpha,s.mass[col]
