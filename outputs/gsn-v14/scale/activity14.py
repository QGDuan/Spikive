"""Fit inhibition confidence on a population of competitive responses.
Instead of weighting every Gaussian equally, estimate a random active
competitor's confidence under the conditional activity and geometric area.
"""
from predict14 import *
def learn(sc,t,keys):
    data,W,G,m,area,a,d,v,L,F,S,H,cut,extend=field(sc,t)
    B=W.clone();B.fill_diagonal_(0)
    outward=normalize(B*m.sqrt()[None])
    inbound=normalize(B.T*m.sqrt()[None])
    peer=(mat(outward,outward.T).clamp(0,1)*mat(inbound,inbound.T).clamp(0,1)).sqrt()
    activity=W.square()*m
    u=activity.sum(1).clamp_min(1.e-8)
    x=(activity*cut).sum(1)/u
    def rank(weight):return cdf(x,weight)[:,None]
    h=rank(m*x);r=rank(m*u*x);z=rank(area*x)
    def release(k):return odds(W*(1-cut*(1-peer*(1-k))),extend)
    for key in keys:
        if key=='scharge':y=release(h)
        elif key=='spressure':y=release(r)
        elif key=='senergy':y=release(z)
        elif key=='ssplit':y=release(pair(h).sqrt())
        elif key=='sreal':y=release(h*h)
        elif key=='sunit':y=release(pair(h))
        elif key=='ssustain':y=release(pair(r))
        else:raise KeyError(key)
        output(data,key,y)
if __name__=='__main__':run(learn,sys.argv[1:])
