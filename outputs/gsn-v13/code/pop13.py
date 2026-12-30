"""Recurrent competition tempered by the measured response volume.
A compact population is more likely to be a separate instance if it also
occupies a small fraction of the response volumes in the same field."""
from growth13 import *
def learn(m,keys):
    W=m.B
    limited=read(m,'gentle')
    credible=read(m,'credible')
    D=m.mass
    activity=W.square()*D
    volume=activity.sum(1).clamp_min(1.)
    a=cdf(activity.square().sum(1)/volume.square(),D)[:,None]
    s=cdf(volume,D)[:,None]
    small=1-s
    # p(compact | own response) with a uniform area-rank reference.
    odds=small*a
    post=odds/(odds+s*(1-a)).clamp_min(1e-12)
    hard=limited
    # Row-specific veto. Uncertain receivers are allowed to keep their own support.
    for k in keys:
        if k=='volume':y=W-(W-hard)*small
        elif k=='vpair':y=W-(W-hard)*small*small.T
        elif k=='union':y=W-(W-hard)*(1-s*s.T)
        elif k=='short':y=W-(W-hard)*post
        elif k=='either':y=W-(W-hard)*post*post.T
        elif k=='veto':y=W-(W-credible)*small
        elif k=='conflict':y=W-(W-credible)*(1-s*s.T)
        elif k=='correct':
            # Inhibition contributes when the receiving endpoint belongs to the same small scale.
            y=W-(W-hard)*small.T
        elif k=='fraction':
            # Relative support in units of a typical response.
            typ=(volume*D).sum()/D.sum()
            y=W-(W-hard)*(typ/(typ+volume[:,None]))
        else:raise ValueError(k)
        save(k,m,y)
if __name__=='__main__':main(learn,sys.argv[1:])
