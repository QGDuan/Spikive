"""Ablate row and column shape in a supervised-free synapse learning objective."""
from fit16 import *
def compose(s,t,names):
    tag=job(s,t)
    d=R/'mix'/tag
    c=np.fromfile(d.with_suffix('.codes'),'<u2').reshape(4,-1)
    w=np.fromfile(d.with_suffix('.cal'),'u1').reshape(3,K,K)
    out={k:[]for k in names}
    _,x=ply(V/f'ply/{s}/{t}.ply')
    f=torch.nn.functional.normalize(tensor(x[:,61:93].copy())).cpu().numpy()
    for k in range(3):
        W=tensor(w[k])/255
        m=tensor(np.bincount(c[k],minlength=K)if k!=2 else np.bincount(c[2:].flatten(),minlength=K)*.5);m[0]=0
        def align(x):
            v=x@m
            norm=x.square()@m
            gram=(x*m)@x.T
            equiv=gram/torch.sqrt(norm[:,None]*norm[None,:]).clamp_min(1e-8)
            return equiv.clamp(0,1),norm/v.clamp_min(1e-8),norm
        F,quality,area=align(W);B,inv,vol=align(W.T)
        sigmoid=(F*B).sqrt()
        mutual=W*W.T
        ordinal=torch.argsort(area,stable=True)
        pct=torch.zeros_like(m);pct[ordinal]=(m[ordinal].cumsum(0)-.5*m[ordinal])/m.sum()
        z=pct[:,None];q=quality[:,None]
        # Source and target can each be a part of a larger coherent region.
        alt=torch.maximum(W,W.T)
        H=incidence(c[k]) if k<2 else .5*(incidence(c[2])+incidence(c[3]))
        mu=tensor(H.T@f)/m[:,None].clamp_min(1);mu[0]=0
        centroid=(W*m)@mu/(W@m)[:,None].clamp_min(1e-8)
        diff=1-(mu*centroid).sum(1)
        ix=torch.argsort(diff,stable=True)
        hete=torch.zeros_like(m);hete[ix]=(m[ix].cumsum(0)-.5*m[ix])/m.sum()
        eta=hete[:,None]
        delta=W*(1-W)*(sigmoid-z)
        for name in out:
            if name=='mixed':y=W+delta*eta
            elif name=='between':y=W+delta*(eta*eta.T).sqrt()
            elif name=='patch':y=W+delta*eta.T
            elif name=='overlap':y=W+delta*(1-q)
            elif name=='context':y=W+(sigmoid-W)*(1-q)
            elif name=='resolve':y=W+(sigmoid.square()-W)*(1-q)
            elif name=='promote':y=W+W*(1-W)*(2*sigmoid-1)
            elif name=='restore':y=W+(alt*sigmoid-W)*(1-q)
            elif name=='forward':y=W+(F-W)*(1-q)
            elif name=='back':y=W+(B-W)*(1-q)
            elif name=='radius':y=W+W*(1-W)*(sigmoid-z)
            elif name=='pair':y=W+W*(1-W)*(sigmoid-(1-z))
            elif name=='scale':y=W+(sigmoid-W)*(1-q)*z
            else:raise KeyError(name)
            y.fill_diagonal_(1);y[0]=0;y[:,0]=0
            out[name].append((y.clamp(0,1)*255).round().byte().cpu().numpy())
    for k,v in out.items():
        p=R/'study'/k;p.mkdir(exist_ok=True,parents=True)
        np.stack(v).tofile(p/tag)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for s in SCENES:
        for t in FIELDS:compose(s,t,sys.argv[1:])
        print('done',s)
