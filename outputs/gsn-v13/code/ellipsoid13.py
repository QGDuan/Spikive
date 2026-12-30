"""Learn a directional receptive field from intrinsic co-firing moments.
A Student scale iteration bounds the leverage of a few foreign contacts.
All calculations concern this single field's non-query training responses.
"""
from source13 import *
def variance(W,X,D,norm=False):
    # Per-address conditional means and covariance traces of that field in world space.
    # Inputs D are opacity-weighted Gaussian areas, normalized locally before fitting.
    def estimate(p):
        m=p@D
        mu=(p@(D[:,None]*X))/m[:,None].clamp_min(1.e-9)
        sq=(mu*mu).sum(1)
        e=(p@(D*X.square().sum(1)))/m.clamp_min(1.e-9)
        dist=(sq[:,None]+X.square().sum(1)[None,:]-2*mu@X.T).clamp_min(0)
        var=(e-sq).clamp_min(1.e-10)
        return mu,var,dist
    p=W.square()
    mu,var,dist=estimate(p)
    for _ in range(3):
        # Source field is a second observation of its own center.
        center=(mu-X).square().sum(1)
        scale=(var+center).clamp_min(1.e-10)
        own=(X.square().sum(1)[:,None]+X.square().sum(1)[None,:]-2*X@X.T).clamp_min(0)
        mu,var,dist=estimate(p/(1+(own/scale[:,None])))
    return mu,var,dist,own
def run(m,keys):
    W=m.B;w=m.opacity.sqrt()
    q=m.pool(m.X,w)
    # prevent distant outliers skewing the estimated position of an address
    x=m.X-q[m.ix];s=x.square().sum(1)
    v=m.pool(s[:,None],w).flatten()
    w=w/(1+s/v[m.ix].clamp_min(1.e-9))
    X=m.pool(m.X,w)
    X=X-X.mean(0)
    X=X/X.std().clamp_min(1.e-8)
    F=normalize(m.pool(m.F,w))
    C=m.pool(m.C,w)
    D=torch.bincount(m.ix,weights=w,minlength=2048);D[0]=0
    h=m.get('link24')
    P=m.get('contrast')
    # Estimate robust within-instance scatter at two independent scales
    def learn(E,T):
        b,v,d,own=variance(T,E,D)
        a=(b-E).square().sum(1)
        r=(v+a).clamp_min(1.e-9)
        # a stable Cauchy kernel from the mean interpoint distance
        return 2*r[:,None]/(r[:,None]+own),2*v[:,None]/(v[:,None]+d)
    A,B=learn(X,W)
    N,J=learn(X,h)
    R,C0=learn(C,W)
    F0,F1=learn(F,W)
    def correct(p,ratio):
        return p*ratio/(p*ratio+1-p).clamp_min(1e-8)
    for key in keys:
        if key=='radius':Y=correct(W,A)
        elif key=='mean':Y=correct(W,B)
        elif key=='sharp':Y=correct(W,(A*F0).sqrt())
        elif key=='surface':Y=correct(W,(A*F0*R).pow(1./3))
        elif key=='product':Y=correct(W,A*F0)
        elif key=='local':Y=correct(W,(A*N).sqrt())
        elif key=='novelty':Y=correct(W,torch.minimum(A,F0))
        elif key=='center':Y=correct(W,(A*B).sqrt())
        else:raise ValueError(key)
        save(key,m,Y)
if __name__=='__main__':main(run,sys.argv[1:])
