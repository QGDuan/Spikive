"""Co-activation and hysteresis over a heterogeneous surface.
Each source/target uses its own area and Gaussian-count CDF. Broad
fields can retain small fragments that are reached in both directions."""
from area13 import *
def learn(sc,t,keys):
    (meta,c,M,W,S,H,m,area,_),p=profiles(sc,t,False)
    a,_,_,d,v=[x[:,None] for x in p[:5]]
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
    veto=pair(a*d)*sep
    broad=torch.maximum(H,W.T)
    def cooperate(P,evidence):return (P+P*evidence)/(1+P*evidence)
    def fitted(conf,x):return cooperate(W*(1-veto*conf),x*broad)
    for name in keys:
        if name=='consensus':y=fitted(pair(v).sqrt(),(1-v).square())
        elif name=='conserve':y=fitted(v,(1-v).square())
        elif name=='mutual':y=fitted(pair(a),(1-v).square())
        elif name=='inhibitonly':y=W*(1-veto*pair(a))
        elif name=='facilonly':y=cooperate(W,(1-v).square()*broad)
        elif name=='reserve':y=fitted(pair(a*v).sqrt(),(1-v).square())
        elif name=='adaptive':y=fitted(pair(v),(1-v).square())
        elif name=='relative':y=fitted(pair(a),(1-v)*(1-d))
        elif name=='dampen':y=fitted(1.-broad,(1-v).square())
        elif name=='biased':y=fitted(pair(a*v).sqrt(),(1-v))
        elif name=='facilitate':y=fitted(v,(1-v))
        else:raise ValueError(name)
        q=(255*y.clamp(0,1)).round().byte().cpu().numpy()
        save(sc,t,c,meta,name,q,operator_name=name,reference=sh(M['linked']),operator=sh(G.cpu().numpy()),scale=sh(torch.cat((a,v,d),1).cpu().numpy()))
    print(sc,t,torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(1)
    for t in teachers:
        for sc in scenes:learn(sc,t,sys.argv[1:])
