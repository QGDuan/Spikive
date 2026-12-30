"""Fit the same-model broad vs. local response using soft-Dice consistency with independent graph diffusion."""
from self12_combo import *
def fields(sc,t,names):
    tag=sc+'_'+t
    c=np.fromfile(tmp/'link24'/(tag+'.idx'),'u2')
    info,L=load(sc,t,'link24')
    assert info['idx']==sha(c)
    get=lambda k:load(sc,t,k,info)[1]
    S,B=map(get,['hsmall','hlarge'])
    P,A=map(get,['contrast','assoc'])
    mass=np.bincount(c,minlength=2048).astype('f4')
    mass[0]=0
    def avg(x):return (x*mass).sum(1,keepdims=True)
    def agreement(x,y):
        return 2*avg(x*y)/np.maximum(avg(x*x)+avg(y*y),1.e-6)
    def rank(x):
        i=np.argsort(x.ravel(),kind='stable')
        value=mass[i].cumsum(0)/mass.sum()
        value[i]=value.copy()
        return value[:,None]
    local=.5*(P+L)
    broad=.5*(A+B)
    # Rank by gain in self-consistency. This is a field CDF, no test stimulus is needed.
    alpha=rank(agreement(A,B)-agreement(P,S))
    outputs={'gain3':alpha*broad+(1-alpha)*local}
    if 'gain1' in names:
        M,G=map(get,['hmid','hwide'])
        multiscale=.5*(A+.25*(S+M+B+G))
        outputs['gain1']=alpha*multiscale+(1-alpha)*local
    for name in names:
        kind='re'+name
        p=tmp/kind/tag
        p.parent.mkdir(exist_ok=True)
        x=outputs[name]
        assert np.isfinite(x).all()
        W=np.rint(x.clip(0,1)*255).astype('u1')
        np.fill_diagonal(W,255);W[0]=0;W[:,0]=0
        c.tofile(p.with_suffix('.idx'));W.tofile(p.with_suffix('.aff'))
        meta=dict(kind=kind,W=sha(W),density=float((W>0).mean()),selection=sha(alpha),steps=[8,24,32,128,512],probe=[4,8,8,16,32])
        p.with_suffix('.json').write_text(json.dumps(info|meta))
    print(sc,t,names,flush=True)
def run_target(arg):fields(*arg)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4)as pool:
        list(pool.map(run_target,[(sc,t,sys.argv[1:])for sc in 'horse garden room truck lounge bonsai scan97 scan24'.split()for t in 'sam1 sam2 dinov3 radio'.split()]))
