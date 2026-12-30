"""Competing assemblies inhibit each other only when the two surface
domains remain distinct under independent probing from both directions."""
from scale13 import *
def run(sc,t,names):
    tic=time.time()
    meta,c,M=load(sc,t,('linked','hsmall','hlarge'))
    W,S,B=[to(a.copy()).float()/255 for a in M.values()]
    m=to(np.bincount(c,minlength=K).astype('f4'));m[0]=0
    G=edge_graph(meta,c,W)
    stats,Ks=diffuse(G,W,m);agreement,stability,size=stats.unbind(1)
    act=W.square()*m[None,:]
    volume=act.sum(1).clamp_min(1.)
    collision=act.square().sum(1)/volume.square()
    a=cdf(collision,m)[:,None]
    def estimate(v):
        fit=(size.clamp_min(1.)/v[None]).log2()
        likelihood=(stability*agreement).square()*torch.exp(-fit.square())
        weight=likelihood/likelihood.sum(0).clamp_min(1.e-16)
        out=torch.zeros_like(W)
        for i,k in enumerate(Ks):out.addcmul_(weight[i,:,None],k)
        return out
    # Distinct local responses can suppress co-firing. At a coarse scale an
    # extension still needs both broad semantic agreement and surface support.
    local=estimate(volume*.5)
    stretch=estimate(volume*2.)
    def contact(x):return torch.maximum(x,x.T)
    def mutual(x):return torch.minimum(x,x.T)
    local_max=contact(local)
    separate=(1-local_max)*(1-contact(S))
    correct=mutual(B)*mutual(stretch)
    # Geometric intersection penalizes discontinuity only when neither endpoint
    # can reach across. This protects small addresses attached to large ones.
    aliases=(a*a.T).sqrt()
    confidence=aliases*separate
    large=torch.maximum(W,(W*correct).sqrt())
    # Local conflict evidence requires both a compact source and target
    # in the same field. Weak directional evidence decays rapidly.
    veto=confidence.square()
    open_edge=(1-a)*torch.maximum(B,stretch)
    support=(open_edge-W).clamp_min(0)
    base=W*(1-veto)
    limited=W*(1-veto*aliases.square())
    out={
        'balanced': base+support*.25,
        'gentle': limited,
        'credible': W*(1-veto.square()),
        'aperture': limited+support*.25,
        'bridge': W*(1-veto.square())+(1-a)*(large-W),
    }
    for name in names:
        r=out[name]
        assert r.isfinite().all()
        q=(255*r.clamp(0,1)).round().byte().cpu().numpy()
        save(sc,t,c,meta,name,q,operator_name=name,reference=sh(M['linked']),operator=sh(G.cpu().numpy()),scale=sh(a.cpu().numpy()))
    print(sc,t,round(time.time()-tic,3),torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(1)
    for t in os.environ.get('BF_TEACHERS',' '.join(teachers)).split():
        for sc in os.environ.get('BF_SCENES',' '.join(scenes)).split():run(sc,t,sys.argv[1:])
