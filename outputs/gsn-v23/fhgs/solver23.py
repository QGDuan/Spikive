"""Two convex group objectives, a shared ridge and a four-coordinate nonnegative cone."""
from itertools import product
import numpy as np
ARMS=('Self23','Mean23','Native23')
def value(h,x):
    return x@(h[:-1,:-1]@x-2*h[:-1,-1])
def solve(h):
    """Enumerate faces of the nonnegative (residual) orthant. Structural inputs are free."""
    y=np.zeros(10)
    for active in product((True,False),repeat=4):
        ids=np.array([True]*6+list(active))
        a=h[:-1,:-1];b=h[:-1,-1]
        y[:]=0
        y[ids]=np.linalg.solve(a[ids][:,ids],b[ids])
        grad=a@y-b
        if (y[6:]>=-1.e-9).all() and (grad[~ids]>=-1.e-12).all():
            y[6:]=np.maximum(y[6:],0)
            return y
    raise ArithmeticError("KKT check failed")
def fit(blocks,g,minimax=True):
    # Each H includes a final column r, making Q+1 the squared projection of [w;-1].
    assert blocks.shape==(len(g),11,11) and np.isfinite(blocks).all()
    assert np.allclose(blocks[:,-1,-1],1,atol=1.e-4)
    h=blocks.mean(0)
    ridge=np.diag(np.maximum(np.diag(h),1.e-12))/len(g)
    primary=blocks[g].mean(0); secondary=blocks[~g].mean(0) if (~g).any() else primary
    if minimax and (~g).any():
        def mix(q):
            w=solve(primary*q+secondary*(1-q)+ridge)
            return value(primary-secondary,w),w
        if mix(0.)[0]<=0.:q=0.
        elif mix(1.)[0]>=0.:q=1.
        else:
            lo,hi=0.,1.
            for _ in range(48):
                q=(lo+hi)*.5
                if mix(q)[0]>0:lo=q
                else:hi=q
            q=(lo+hi)*.5
    else:q=float(g.mean())
    use=primary*q+secondary*(1-q)
    w=solve(use+ridge)
    dual=value(use,w)
    a,b=value(primary,w),value(secondary,w)
    if minimax:
        assert abs(dual-max(a,b))<=1.e-9
        assert max(a,b)<=1.e-9
    return w,dict(mix=q,primary=a,secondary=b,dual=dual,ridge=(w@ridge[:-1,:-1]@w),
                  w=w.tolist(),span=int(np.count_nonzero(w)))
def split(g,row):
    return [float(np.mean(row[x]))for x in (g,~g)if x.any()]
