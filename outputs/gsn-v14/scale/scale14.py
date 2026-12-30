"""Learn same-field, instance-scale contact and completion operators.

The workspace must expose V12's independent frozen field+hierarchy and V13's
geometry reader. Evaluation coordinates, outputs and classes are not inputs.
"""
from area13 import *
def pair(x):return x*x.T
def either(x):return torch.maximum(x,x.T)
def both(x):return torch.minimum(x,x.T)
def odds(p,e):return (p+p*e)/(1.+p*e)
def mat(a,b):return (a.half()@b.half()).float()
def raw(x):return (255*x.clamp(0,1)).round().byte().cpu().numpy()
def graph_fit(G,W,m):
    stats,Ks=diffuse(G,W,m)
    agreement,stability,size=stats.unbind(1)
    volume=W.square()@m
    def mean(expand):
        fit=(size.clamp_min(1.)/(volume.clamp_min(1.)*expand)[None]).log2()
        likelihood=(stability*agreement).square()*torch.exp(-fit.square())
        weight=likelihood/likelihood.sum(0).clamp_min(1.e-16)
        out=torch.zeros_like(W)
        for i,q in enumerate(Ks):out.addcmul_(weight[i,:,None],q)
        return out
    return mean(.5),mean(2.)
def field(sc,t):
    (meta,c,M,W,S,H,m,area,_),p=profiles(sc,t,False)
    G=edge_graph(meta,c,W)
    L,F=graph_fit(G,W,m)
    a,r,b,d,v=(q[:,None] for q in p)
    risk=(1.-either(L))*(1.-either(S))
    cut=pair(a*d)*risk.square()*pair(a)
    extend=(1-v).square()*torch.maximum(H,W.T)
    # Recreate the old V13 model for a controlled, pointwise comparison.
    old=odds(W*(1-cut),extend)
    old_stamp=json.loads((Path(os.environ['B13'])/'models/scale13'/f'{sc}_{t}.json').read_text())
    assert sh(raw(old))==old_stamp['original'] and sh(c)==old_stamp['idx']
    trace=dict(reference=sh(M['linked']),area=sh(area.cpu().numpy()),operator=sh(G.cpu().numpy()),old=old_stamp['original'],scale=sh(torch.cat([a,d,v],1).cpu().numpy()))
    return (sc,t,c,meta,trace),W,G,m,area,a,d,v,L,F,S,H,cut,extend

def output(data,name,y):
    sc,t,c,meta,trace=data
    assert y.isfinite().all()and y.shape==(K,K)
    save(sc,t,c,meta,name,raw(y),operator_name=name,**trace)

def learn(sc,t,keys):
    data,W,G,m,area,a,d,v,L,F,S,H,cut,extend=field(sc,t)
    # Latent contact on the projection graph; the contribution of each
    # endpoint is excluded from the peer prediction to avoid self-copy.
    B=W.clone();B.fill_diagonal_(0)
    wt=normalize(B*m.sqrt()[None])
    incoming=normalize(B.T*m.sqrt()[None])
    p=mat(wt,wt.T).clamp(0,1)
    q=mat(incoming,incoming.T).clamp(0,1)
    peer=(p*q).sqrt()
    broad=either(F)
    confidence=both(H)
    # A receiver whose neighboring addresses support the sender can
    # regain mass. A common repeated texture must also have nearby support.
    D=G.clone();D.fill_diagonal_(0)
    P=D/D.sum(1,keepdim=True).clamp_min(1.e-12)
    returnmass=mat(B,P.T).clamp(0,1)
    agreement=(returnmass*peer).clamp(0,1)
    for key in keys:
        if key=='sodds':
            # A cut multiplies the odds rather than absolute probability.
            y=odds(odds(W,-cut.clamp_max(1.-1.e-7)),extend)
        elif key=='srelate':
            # Consider coarse-scale contact before accepting a split.
            y=odds(W*(1-cut*(1-broad)*(1-either(H))),extend)
        elif key=='speer':
            # Inhibit a pair only when neither neighborhood predicts the other.
            y=odds(W*(1-cut*(1-peer)),extend)
        elif key=='sbridge':
            # Promote discontinuous regions only with reciprocal evidence.
            y=odds(W*(1-cut*(1-agreement)),extend+agreement*(1-W))
        elif key=='sfield':
            # Fragments with strong reverse response support and many incoming
            # contacts can recover even if their own forward field is small.
            y=odds(W*(1-cut*(1-both(W))),extend+((W.T-W).clamp_min(0)*peer))
        elif key=='sretain':
            # Heterogeneous assemblies with broad mutual support are protected.
            y=odds(W*(1-cut*(1-either(torch.maximum(W,H)))),extend)
        else:raise KeyError(key)
        output(data,key,y)
def run(fn,keys):
    torch.cuda.set_per_process_memory_fraction(.135)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(1)
    with torch.no_grad():
        for t in teachers:
            for sc in scenes:
                start=time.monotonic()
                fn(sc,t,keys)
                print(sc,t,round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':run(learn,sys.argv[1:])
