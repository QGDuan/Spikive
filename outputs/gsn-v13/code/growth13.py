"""Inhibitory cross-scale separation with adaptive facilitation.
Use the effective support's inverse participation to estimate broad-scale reliability.
No per-scene settings, no task targets, no user interaction in this stage.
"""
from source13 import *
def read(m,k):
    p=Path(os.environ['BANK13'])/k/m.key
    h=json.loads(p.with_suffix('.json').read_text())
    assert h['scene']==m.sc and h['teacher']==m.t and h['feature']==m.meta['feature_sha']and h['idx']==hashbytes(m.ib)
    b=p.with_suffix('.aff').read_bytes();assert hashbytes(b)==h['W']
    m.sources[k]=h['W']
    return device(np.frombuffer(b,'u1').reshape((2048,2048)).copy()).float()/255.
def cdf(x,m):
    o=x.argsort(stable=True);y=torch.empty_like(x)
    y[o]=(m[o].cumsum(0)-.5*m[o])/m.sum()
    return y
def learn(m,keys):
    W=m.B;D=m.mass
    limited=read(m,'gentle')
    credible=read(m,'credible')
    act=W.square()*D
    size=act.sum(1).clamp_min(1.)
    alias=cdf(act.square().sum(1)/size.square(),D)
    wide=(1-alias)[:,None]
    # Auxiliary postsynaptic response in a less compact part of its own field.
    C=normalize(m.pool(m.F,m.opacity))
    S=(C@C.T).clamp_min(0.)
    H=m.get('hlarge')
    # Broader regions benefit from re-entry if one direction sees the other.
    recur=torch.maximum(W,W.T)
    def lift(P,x):return (P*(1+x))/(1+x*P)
    def lower(P,x):return P/(1+x*(1-P))
    for k in keys:
        if k=='spread':y=lift(limited,wide)
        elif k=='recover':y=lift(limited,wide**2)
        elif k=='dual':y=lift(limited,wide*wide.T)
        elif k=='complete':y=lift(credible,wide**2)
        elif k=='flank':y=lift(limited,(recur-W)*wide*2.)
        elif k=='cofire':y=lift(limited,wide*S)
        elif k=='extend':y=lift(limited,wide*H)
        elif k=='prioritize':y=lift(credible,wide**2*wide.T)
        elif k=='compact':y=lower(limited,alias[:,None]**2)
        elif k=='diverse':y=lift(lower(limited,alias[:,None]**3),wide**2)
        else:raise ValueError(k)
        save(k,m,y)
if __name__=='__main__':main(learn,sys.argv[1:])
