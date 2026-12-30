"""CPU checks independent of clicks. Run after the short archives have been sealed."""
import itertools
import numpy as np
from archive22 import load,original,record
from data15 import sha

def verify_matching():
    rng=np.random.default_rng(981)
    n=7
    sets=np.array(list(itertools.product((0.,1.),repeat=n)))
    for case in range(128):
        a=rng.dirichlet(np.ones(n+1))
        ids=rng.integers(0,n,18)
        b=rng.dirichlet(np.ones(len(ids)+1))
        c=np.r_[np.bincount(ids,weights=b[:-1],minlength=n),b[-1]]
        tv=np.abs(a-c).sum()/2.
        remaining=a[:-1].copy()
        gain=0.
        for i,u in enumerate(ids):
            weight=min(remaining[u],b[i])
            remaining[u]-=weight
            gain+=b[i]-weight
        algorithm=(remaining.sum()+gain+abs(a[-1]-b[-1]))/2.
        assert abs(algorithm-tv)<1.e-14
        # Enumerate every selection over physical sources. Background is never selected.
        scores=sets@a[:-1]
        new=sets@c[:-1]
        assert abs(np.abs(scores-new).max()-tv)<1.e-14
        cert=np.abs(scores-.5)>tv+1.e-12
        assert np.array_equal(scores[cert]>.5,new[cert]>.5)
        coarse=np.r_[np.bincount(np.arange(n)%3,weights=a[:-1]-c[:-1]),a[-1]-c[-1]]
        assert np.abs(coarse).sum()/2<=tv+1.e-14

def rejected(fn):
    try:fn()
    except AssertionError:return
    raise ValueError('integrity guard unexpectedly accepted altered data')

def verify_source():
    s,t,mode='scan97','sam1','BoundShort'
    h,x,r=base=original(s,t)
    header,y,ix,parents,info=load(s,t,mode,base)
    def validate():
        checks=record(s,t,mode,h,x,r,y,ix)
        assert all(info[k]==v for k,v in checks.items())
        assert sha(parents)==checks['parent_sha']
    validate()
    # Alter exactly one bit without writing to disk.
    y.view('<u4')[0,61]^=1
    rejected(validate)
    y.view('<u4')[0,61]^=1
    y.view('<u4')[0,6]^=1
    rejected(validate)
    y.view('<u4')[0,6]^=1
    ix[:2]=ix[1::-1].copy()
    rejected(validate)
    ix[:2]=ix[1::-1].copy()
    parents[0]^=1
    rejected(validate)
    parents[0]^=1
    validate()
    rejected(lambda:load(s,t,mode,original(s,'sam2')))

if __name__=='__main__':
    verify_matching()
    print('Checked 128 random families against all 128 UID masks each.')
    verify_source()
    print('Corrupted feature, appearance, UID, parent and foreign-teacher base all refused.')
