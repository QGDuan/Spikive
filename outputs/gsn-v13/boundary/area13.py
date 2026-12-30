"""Learn whether a concentrated response also occupies a small physical surface."""
from scale13 import *
def patch(meta,c):
    # Integrated opacity of a tangential 2D Gaussian is 2*pi*alpha*r0*r1.
    # Remove the common constant. Bound unsupported splats by the neighborhood
    # area using a smooth harmonic mean with squared local spatial spacing.
    f,g=cloud(meta)
    x=to(g[:,:3])
    adj=to(np.fromfile(cache/f"{meta['scene']}.adj",'<u4').reshape(-1,12).astype('i8'))
    density=(x-x[adj[:,3]]).square().sum(-1)
    val=to(g[:,55:57]).sum(-1).exp()*to(g[:,54]).sigmoid()
    support=val*density/(val+density).clamp_min(1.e-24)
    support=support/safe_quantile(support)
    # Fixed-point deterministic sums over the original Gaussian IDs.
    bins=to(c.astype('i8'))
    a=torch.zeros(K,dtype=torch.int64,device='cuda')
    a.index_add_(0,bins,(support.clamp_max(2.**30)*2**20).round().long())
    assert torch.all(a>=0) and support.isfinite().all()
    a=a.float()/2**20
    a[0]=0
    return a
def safe_quantile(x):return x.median().clamp_min(1.e-18)
def profiles(sc,t,sampled=True):
    meta,c,M=load(sc,t,('linked','hsmall','hlarge'))
    W,S,H=[to(a.copy()).float()/255 for a in M.values()]
    m=to(np.bincount(c,minlength=K).astype('f4'));m[0]=0
    curves=None
    if sampled:
      with np.load(cache/f'surface/{sc}_{t}.npz')as z:
        assert str(z['identity'])==sh(c) and str(z['input'])==sh(M['linked'])
        curves=to(z['heat']).float()/255.
    area=patch(meta,c)
    act=W.square()*m[None]
    va=W.square()*area[None]
    n=act.sum(1).clamp_min(1.e-6)
    u=va.sum(1).clamp_min(1.e-6)
    collision=act.square().sum(1)/n.square()
    vcollision=va.square().sum(1)/u.square()
    a=cdf(collision,m)
    r=cdf(vcollision,area)
    b=cdf(-n,m)
    d=cdf(-u,area)
    v=cdf(-u,m)
    if not sampled:
        return (meta,c,M,W,S,H,m,area,curves),(a,r,b,d,v)
    # Growth observed in the actual point graph, prior to extrapolation.
    size=curves@m
    surf=curves@area
    ret=((size[2]+1)/(size[3]+1)).clamp_max(1)
    aret=((surf[2]+1)/(surf[3]+1)).clamp_max(1)
    # The probability that the receiving region is revisited under its own
    # affinity distribution. Geometric returns must agree with the field.
    found=(curves[3]*W)@m / n
    proximity=(curves[3]*W)@m / size[3].clamp_min(1.e-6)
    j=cdf(ret,m)
    k=cdf(aret,m)
    y=cdf(-found,m)
    h=cdf(proximity,m)
    return (meta,c,M,W,S,H,m,area,curves),(a,r,b,d,v,j,k,y,h,ret,found,proximity)
def run(sc,t,names):
    tic=time.time()
    sampled=bool(set(names)&{'standoff','peakarea','areaflow'})
    (meta,c,M,W,S,H,m,area,curves),p=profiles(sc,t,sampled)
    a,_,_,d,v=[x[:,None] for x in p[:5]]
    # v is the probability that a randomly chosen Gaussian belongs to a
    # response of larger surface area. d is the corresponding probability
    # for a random infinitesimal element of surface area.
    G=edge_graph(meta,c,W)
    stats,Ks=diffuse(G,W,m)
    agreement,stability,size=stats.unbind(1)
    volume=W.square()@m
    fit=(size.clamp_min(1.)/(volume.clamp_min(1.)*.5)[None]).log2()
    likelihood=(stability*agreement).square()*torch.exp(-fit.square())
    weight=likelihood/likelihood.sum(0).clamp_min(1.e-16)
    out=torch.zeros_like(W)
    for i,q in enumerate(Ks):out.addcmul_(weight[i,:,None],q)
    sep=((1-torch.maximum(out,out.T))*(1-torch.maximum(S,S.T))).square()
    def pair(x):return x*x.T
    # Every area fit uses the same frozen inputs, including the same
    # support estimated from tangent area and local sampling density. No task-specific tuning.
    mixed=(v*d).sqrt()
    veto=pair(a).square()*sep
    protected=W*(1-veto*pair(mixed))
    # Margin relaxation supported by a broad response of this field.
    def cooperate(P,evidence):return (P+P*evidence)/(1+P*evidence)
    veto2=pair(a*d)*sep
    out={
      'cutarea': W*(1-pair(v).square()*sep),
      'coupled': W*(1-veto2),
      'island': protected,
      'restore': cooperate(protected,(1-v).square()*H),
      'lamina': cooperate(W*(1-veto2),(1-v).square()*torch.maximum(H,W.T)),
    }
    if sampled:
        j,_,_,_,ret,_,proximity=[x[:,None] for x in p[5:]]
        # Require additional evidence of persistence for strong inhibition
        # when a large response consists of several compact fragments.
        certainty=torch.maximum(v,j)
        pooled=proximity.clamp(0,1)*ret.clamp(0,1)
        area_contact=pair(a*mixed)*(1-curves[3]).pow(3)
        out.update({
          'areaflow': W*(1-area_contact),
          'standoff': W*(1-veto2*pair(certainty)),
          'peakarea': W*(1-pair(a*torch.maximum(pooled,mixed))*sep),
        })
    for name in names:
        r=out[name]
        assert r.isfinite().all()
        q=(255*r.clamp(0,1)).round().byte().cpu().numpy()
        save(sc,t,c,meta,name,q,operator_name=name,reference=sh(M['linked']),area=sh(area.cpu().numpy()),operator=sh(G.cpu().numpy()),scale=sh(mixed.cpu().numpy()))
    print(sc,t,round(time.time()-tic,3),torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(1)
    for t in os.environ.get('BF_TEACHERS',' '.join(teachers)).split():
        for sc in os.environ.get('BF_SCENES',' '.join(scenes)).split():run(sc,t,sys.argv[1:])
