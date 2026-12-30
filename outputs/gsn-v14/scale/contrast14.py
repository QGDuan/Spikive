"""Self-calibration by degree-preserving counterfactual contacts.

Two conditional contact hypotheses have *the same direct synaptic strength*
by construction. Distinguish actual local contact from shuffled support using
only this teacher's co-activation profiles. Full-batch logistic regression is
fit independently in each reconstruction, with no image/object labels.
"""
from predict14 import *
from scipy.special import expit

def conditional_fit(G,W,m,X,sc,t):
    # Fit every off-diagonal nonzero address pair under both hypotheses.
    # Sample weights are reduced exactly on CPU to eliminate GPU histogram races.
    code=raw(W).astype('i4')
    idx=np.flatnonzero(((code>0)&(code<255)&(~np.eye(K,dtype=bool))).ravel())
    src,dst=np.divmod(idx,K)
    pos=G.cpu().numpy().astype('f8')
    np.fill_diagonal(pos,0)
    mass=pos.sum(1)
    neg=mass[src]*mass[dst]
    positive=pos[src,dst]
    group=code[src,dst]
    # Match direct W levels exactly. The two classes have equal prior.
    neg_mass=np.bincount(group,weights=neg,minlength=256)
    pos_mass=np.bincount(group,weights=positive,minlength=256)
    negative=neg*(pos_mass/np.maximum(neg_mass,1e-15))[group]
    assert positive.sum()>0 and np.allclose(positive.sum(),negative.sum())
    prior=positive+negative
    strength=prior.sum()
    weights=prior/strength
    targets=positive/strength
    # Keep all weighted pairs in the regression. Effective sample size
    # calibrates regularization without a held-out segmentation threshold.
    rows=to(src);cols=to(dst)
    ux=torch.stack([x[rows,cols] for x in X],1)
    design=ux.double().cpu().numpy()
    center=weights@design
    std=np.sqrt(weights@((design-center)**2)).clip(1.e-7)
    sample=(design-center)/std
    D=np.ascontiguousarray(np.c_[np.ones(len(group)),sample])
    neff=1./np.dot(weights,weights)
    trace=np.r_[0.,np.ones(len(X))]/neff
    b=np.zeros(len(X)+1,dtype='f8')
    def objective(b):
        z=D@b
        return np.logaddexp(0,z)@weights-z@targets+.5*(trace*b)@b
    ll=objective(b)
    for step in range(30):
        p=expit(D@b)
        residual=weights*p-targets
        grad=D.T@residual+trace*b
        if np.max(np.abs(grad))<1e-7:break
        hess=(D.T*(weights*p*(1-p)))@D+np.diag(trace)
        update=np.linalg.solve(hess,grad)
        scale=1.
        while objective(b-scale*update)>ll and scale>1e-7:scale*=.5
        b=b-scale*update
        ll=objective(b)
    assert np.max(np.abs(grad))<1e-6 and np.isfinite(ll)
    theta=b[1:]/std
    intercept=float(b[0]-center@theta)
    scores=torch.full_like(W,intercept)
    for x,v in zip(X,theta):scores.add_(x,alpha=float(v))
    note=dict(theta=theta.tolist(),intercept=intercept,ess=float(neff),loss=float(ll),n=len(group),gradient=float(np.max(np.abs(grad))),rounds=step)
    return scores.sigmoid(),note
def learn(sc,t,keys):
    data,W,G,m,area,a,d,v,L,F,S,H,cut,extend=field(sc,t)
    peer,risk,err,alias,A,P=supports(sc,t,W,m,cut,data[2])
    volume=(W.square()@m)[:,None]
    mismatch=(volume-volume.T).abs()/(volume+volume.T).clamp_min(1e-5)
    X=[W.T,A,A.T,P,P.T,peer,pair(a),pair(d),pair(v),pair(alias),pair(err),mismatch]
    p,aux=conditional_fit(G,W,m,X,sc,t)
    data[-1]['logistic']=aux
    prob=pair(p)
    # p is a balanced likelihood of true vs relabeled physical contact.
    # Distinct variants test release only and reciprocal broad support.
    for key in keys:
        if key=='sprotected':y=odds(W*(1-cut*(1-p)),extend)
        elif key=='sreliable':y=odds(W*(1-cut*(1-prob)),extend)
        elif key=='shard':y=odds(W*(1-cut*(p<.5)),extend)
        elif key=='sbalanced':y=odds(W*(1-cut*(1-peer*prob)),extend)
        elif key=='stype':y=odds(W*(1-cut*(1-p*(1-err))),extend)
        elif key=='sfirm':y=odds(W*(1-cut*(1-peer*(1-risk*alias))),extend*either(p))
        elif key=='sboost':y=odds(W*(1-cut*(1-prob)),extend+prob*(1-W)*peer)
        else:raise KeyError(key)
        output(data,key,y)
if __name__=='__main__':run(learn,sys.argv[1:])
