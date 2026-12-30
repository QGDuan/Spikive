"""Cross-validate candidate inhibition by each neuron's response to scale changes.

A conflicting response concentrated in a single pair should not disqualify an
entire group. Its unresolved fraction can be estimated before any user clicks.
"""
from scale14 import *
def supports(sc,t,W,m,cut,c):
    # A and P estimate the same field under full and area-corrected stimuli.
    _,idx,U=load(sc,t,('assoc','contrast'))
    assert np.array_equal(idx,c)
    A,P=[to(z.copy()).float()/255 for z in U.values()]
    B=W.clone();B.fill_diagonal_(0)
    wt=normalize(B*m.sqrt()[None])
    columns=normalize(B.T*m.sqrt()[None])
    peer=((mat(wt,wt.T).clamp(0,1)*mat(columns,columns.T).clamp(0,1))).sqrt()
    # How much claimed mass is contradicted by two independent scales?
    e=W.square()*m
    conflict=(e*cut).sum(1)/e.sum(1).clamp_min(1.e-12)
    risk=cdf(conflict,m)[:,None]
    # Dimension-free weighted uncertainty of activation under stimulus size.
    def instability(x,y):
        return cdf(1-2*((x*y)@m)/(((x*x+y*y)@m).clamp_min(1.e-4)),m)[:,None]
    err=instability(W,A)
    alias=instability(P,A)
    return peer,risk,err,alias,A,P
def learn(sc,t,keys):
    data,W,G,m,area,a,d,v,L,F,S,H,cut,extend=field(sc,t)
    peer,risk,err,alias,A,P=supports(sc,t,W,m,cut,data[2])
    def posterior(r):return r/(r+(1-r)*peer).clamp_min(1e-10)
    def release(x=None,y=None):
        return odds(W*(1-cut*x),extend if y is None else y)
    for key in keys:
        # confidence from local reciprocal grouping and whole-row contradiction.
        if key=='srisk':y=release(1-peer*(1-risk))
        elif key=='sscale':y=release(1-peer*(1-alias))
        elif key=='sagree':y=release(1-peer*(1-err))
        elif key=='sposterior':y=release(posterior(pair(risk)))
        elif key=='smix':y=release(1-peer*(1-(pair(risk)*pair(err)).sqrt()))
        elif key=='srival':y=release(1-peer*(1-risk*err))
        elif key=='salias':y=release(1-peer*(1-pair(risk)*alias))
        elif key=='sresolve':y=release(1-peer*(1-risk*alias))
        else:raise KeyError(key)
        output(data,key,y)
if __name__=='__main__':run(learn,sys.argv[1:])
