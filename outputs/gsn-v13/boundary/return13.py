"""Learn scale from metastability of the current teacher's contact graph.
The only learned inputs are the matching frozen descriptor and V12's independent
synaptic field for that descriptor. Construction does not inspect any click.
"""
from fields import *
import torch
from torch.nn.functional import normalize
to=lambda x:torch.from_numpy(np.ascontiguousarray(x)).cuda()

def edge_graph(meta,c,linked):
    f,g=cloud(meta)
    x=to(g[:,:3]);dc=to(g[:,6:9]);F=normalize(to(f))
    sc=meta['scene']
    adj=to(np.fromfile(cache/f'{sc}.adj','<u4').reshape(-1,12).astype('i8'))
    assert len(adj)==len(c)
    rows=to(c.astype('i8'))
    # Local scale, tied to robust contact order rather than metric units.
    xyz=(x[:,None]-x[adj]).square().sum(-1)
    radius=xyz[:,3].sqrt().clamp_min(1.e-12)
    dist=xyz/(radius[:,None]*radius[adj])
    # Cluster angular errors between physically adjacent surfaces. Normalize
    # appearance in this field's own units. Outlier scores saturate.
    angular=torch.cat([(1-(F[s,None]*F[adj[s]]).sum(-1)).clamp_min(0)for s in torch.arange(len(c),device=x.device).split(32768)])
    color=(dc[:,None]-dc[adj]).square().sum(-1)
    valid=(rows[:,None]>0)&(rows[adj]>0)
    angular/=angular[valid].median().clamp_min(1e-5)
    color/=color[valid].median().clamp_min(1e-5)
    # Noise-robust influence functions for contacts and boundary uncertainty.
    strength=valid/(1+dist)/(1+angular)/(1+color)
    index=rows[:,None]*K+rows[adj]
    G=torch.zeros(K*K,device='cuda',dtype=torch.int64)
    G.index_add_(0,index.ravel(),(strength.ravel()*2**24).round().long())
    G=G.reshape(K,K).float()/2**24
    G=(G+G.T)/2
    return G

def affinity(history,q,keep):
    # Kernel over walk densities from the same surface with two source points.
    # Cosine = sqrt(P^t_ij P^t_ji / P^t_ii P^t_jj) by detailed balance.
    h=q.float()
    d=h.diagonal().clamp_min(1e-8).rsqrt()
    v=(h*d[:,None]*d[None]).clip(0,1)
    v.fill_diagonal_(1);v[0]=0;v[:,0]=0
    history.append(v)
    if len(history)>keep:history.pop(0)

def fit(G,W,mass,steps=14):
    # Symmetric form of a lazy walk and repeated squaring. Relative return
    # rates are invariant to the global scale of the graph conductances.
    d=G.sum(1).clamp_min(1.e-9).rsqrt()
    q=(d[:,None]*G*d[None])
    q.diagonal().add_(1.)
    q*=.5
    prev=[]
    # Similarities compare two response profiles with actual point mass.
    def dice(a,b):
        return (2*((a*b)@mass))/(((a*a+b*b)@mass).clamp_min(1e-6))
    prev.append(torch.eye(K,device='cuda'))
    kernels=[];tracks=[]
    for _ in range(steps):
        affinity(prev,q,3)
        if len(prev)==3:
            a,b,c=prev
            fit=dice(b,W); stable=dice(a,c)
            tracks.append(torch.stack((fit,stable,b@mass)))
            kernels.append(b)
        q=q@q
    score=torch.stack(tracks,0)
    def estimate(beta):
        # Marginalize the Markov time under matching and within-scale stability.
        fit,stable,volume=score.unbind(1)
        weight=(fit*stable.pow(beta)).pow(6)
        weight/=weight.sum(0).clamp_min(1.e-12)
        out=torch.zeros_like(W)
        for i,k in enumerate(kernels):
            out.addcmul_(weight[i,:,None],k)
        return out
    return estimate(1.),estimate(2.),score

def run(sc,t,names):
    tic=time.time()
    meta,c,M=load(sc,t,('linked',))
    W=to(M['linked'].copy()).float()/255
    m=to(np.bincount(c,minlength=K).astype('f4'));m[0]=0
    G=edge_graph(meta,c,W)
    H,J,S=fit(G,W,m)
    for name in names:
        if name=='flow':r=(W+H)*.5
        elif name=='joint':r=(W*H).sqrt()
        elif name=='stable':r=(W+J)*.5
        elif name=='vote':
            # Local inhibition when the independently estimated plateau rejects
            # the candidate. Positive cooperation can expand incomplete objects.
            r=H*H*(3-2*H)
            r=(W+r)*.5
        else:raise KeyError(name)
        assert r.isfinite().all()
        q=(255*r.clamp(0,1)).round().byte().cpu().numpy()
        save(sc,t,c,meta,name,q,operator_name=name,reference=sh(M['linked']),operator=sh(G.cpu().numpy()))
    diag=cache/'diag'
    diag.mkdir(exist_ok=True)
    np.savez(diag/f'{sc}_{t}.npz',curve=S.cpu().numpy())
    print(sc,t,round(time.time()-tic,3),torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(1)
    for t in os.environ.get('BF_TEACHERS',' '.join(teachers)).split():
        for sc in os.environ.get('BF_SCENES',' '.join(scenes)).split():
            run(sc,t,sys.argv[1:])
