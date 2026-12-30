"""Allow adjacent fragments with similar reciprocal response to regain mass.
The learned competition is a soft constraint, not a point-membership mask.
"""
from growth13 import *
def learn(m,keys):
    W=m.B;D=m.mass
    V=read(m,'credible')
    act=W.square()*D
    size=act.sum(1).clamp_min(1.)
    compact=cdf(act.square().sum(1)/(size*size),D)[:,None]
    # Neurons with similar outgoing distributions and repeated activation
    # can support each other despite a locally discontinuous surface.
    Q=normalize(W*D.sqrt())
    echo=(Q@Q.T).clamp(0,1)
    A=m.get('assoc')
    R=(torch.minimum(A,A.T)-W).clamp_min(0)
    H=m.get('hlarge')
    ratio=(torch.minimum(echo,H)-W).clamp_min(0)
    sim=(normalize(m.pool(m.F,m.opacity))@normalize(m.pool(m.F,m.opacity)).T).clamp(0,1)
    def repair(agreement):
        return W-(W-V)*(1-agreement)
    for k in keys:
        if k=='inverse':y=repair(W.T)
        elif k=='echoes':y=repair(echo.square())
        elif k=='refill':y=repair(echo.square())+R*(1-compact)*echo.square()
        elif k=='twin':y=repair(sim.square())+ratio*echo.square()
        elif k=='broad':y=repair(H)+ratio*echo
        elif k=='inward':y=repair(echo)+R*echo.pow(4)
        elif k=='recoverable':y=repair(A.T)+ratio*sim.square()
        elif k=='support':y=repair(torch.minimum(A,A.T))+R*sim.square()*echo.square()
        else:raise ValueError(k)
        save(k,m,y)
if __name__=='__main__':main(learn,sys.argv[1:])
