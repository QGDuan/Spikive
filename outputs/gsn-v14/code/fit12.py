"""Self-supervised Hebbian affinity. Each invocation consumes one model & one scene;
no test positions or previous object information is needed."""
from spatial12 import *
import torch
from torch.nn.functional import normalize
def gpu(x):return torch.from_numpy(np.ascontiguousarray(x)).cuda()
def fit(G,valid,K,rng):
    n=len(G);G=normalize(G)
    ids=np.flatnonzero(valid)
    X=G[gpu(rng.choice(ids,min(49152,len(ids)),replace=False))]
    X=X.half()
    sel=gpu(rng.choice(len(X),K-1,replace=False))
    C=X[sel]
    for _ in range(10):
        j=(X@C.T).argmax(1)
        A=torch.zeros(K-1,len(X),dtype=torch.half,device='cuda')
        A[j,torch.arange(len(j),device='cuda')]=1
        C=normalize((A@X).float()).half();del A
    c=torch.cat([(g.half()@C.T).argmax(1)+1 for g in G.split(24576)]).cpu().numpy()
    c[~valid]=0
    return c
def corr(labels,weights,F,K=2048,seed=187):
    rng=np.random.default_rng(seed)
    n=F.shape[0];v=len(labels)
    descriptor=np.zeros((n,128),'f4')
    masses=np.zeros(n,'f4')
    valid=np.linalg.norm(F,axis=1)>0
    # Random features approximate a group-equality kernel. Fresh basis per view.
    G=torch.zeros((n,128),device='cuda',dtype=torch.float32)
    for a,w in zip(labels,weights):
        M=int(a.max())+1
        d=rng.standard_normal((M,128),dtype='f4')
        d[0]=0
        mass=np.bincount(a,weights=w,minlength=M)
        d/=np.maximum(mass[:,None],1.)**.25
        G+=gpu(d)[gpu(a.astype('i8'))]*gpu(np.sqrt(w))[:,None]
        masses+=w*(a>0)
    # Each SNN uses the model's own 32-D feature and its own feature co-responses.
    G=torch.cat((normalize(G),.5*gpu(F)),1)
    c=fit(G,valid,K,rng)
    del G
    # Class-conditional expectation, probability that two channels co-fired in a joint exposure.
    joint=torch.zeros((K,K),device='cuda')
    hit=torch.zeros_like(joint)
    for a,w in zip(labels,weights):
        u,ix=np.unique(a,return_inverse=True)
        L=len(u)
        counts=np.bincount(c*L+ix.ravel(),weights=w,minlength=K*L).astype('f4').reshape(K,L)
        if u[0]==0:counts[:,0]=0
        vals=gpu(counts);total=vals.sum(1,keepdim=True)
        joint+=total@total.T
        hit+=vals@vals.T
    P=(hit/joint.clamp_min(1e-8)).cpu().numpy()
    P[0,:]=P[:,0]=0
    return c.astype('<u2'),P
def training(sc,t,kind):
    learned=R/f'learn/{kind}'
    learned.mkdir(exist_ok=True,parents=True)
    tag=sc+'_'+t
    if (learned/f'{tag}.json').exists():return
    path=R/kind/f'{tag}.npz'
    for _ in range(1200):
        if path.exists():break
        time.sleep(.5)
    start=time.monotonic()
    F,a=readcloud(sc,t)
    with np.load(path)as z:L=z['code']
    with np.load(R/f'eval/rays/{sc}.npz')as z:
        peak=z['peak'];assert z['views'].tolist()==plan[sc]['train']
    w=np.minimum(1,peak/.1)**.5
    c,P=corr(L,w,F)
    assert sha(a[:,61:93])==sha(F)
    assert np.allclose(P,P.T,atol=2.e-5)
    S=np.rint(P*255).clip(0,255).astype('u1')
    S=np.maximum(S,S.T)
    c.tofile(learned/f'{tag}.idx')
    S.tofile(learned/f'{tag}.aff')
    obj=dict(scene=sc,teacher=t,kind=kind,feature=sha(F),cue=sha(L),view=plan[sc]['train'],idx=sha(c),W=sha(S),n=len(c),active=len(np.unique(c)),density=(S>0).mean(),runtime=time.monotonic()-start)
    (learned/f'{tag}.json').write_text(json.dumps(obj))
    print(tag,kind,obj['active'],round(obj['density'],4),round(obj['runtime'],2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.24)
    for kind in sys.argv[1:]:
        for t in ('dinov3','radio','sam1','sam2'):
            for sc in plan:training(sc,t,kind)
