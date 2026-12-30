"""Strict environment-held-out shared projections. No text labels or target RADIO in fitting.
Each fit uses its training environments' paired 3D descriptors only. The test cloud
provides only the input teacher's own unlabeled PCA basis and descriptor moments.
"""
from s11_mlp import *
from s11_fit import affine
from functools import lru_cache
OUT=R/'models/semcross'
(OUT/'linear').mkdir(parents=True,exist_ok=True)
SAMPLE=24576
@lru_cache(maxsize=8)
def inputs(s,t):
    if t=='sam1u':
        from s11_up import source_up
        x,_=source_up(s)
        chart=np.vstack((np.zeros((1,32)),np.eye(32)))
    else:
        x=field(s,t)
        chart=basis(s,t)
    good=np.any(x,1)
    # A frozen 32-D feature is a normalized, partly whitened observation.
    # Use PCA orientation and inverse scale, cancel the unknown scene offset,
    # then set the total centered source RMS to one.
    chart[0]=-x[good].mean(0,dtype='f8')@chart[1:]
    q=x[good].astype('f8')
    mu=q.mean(0)
    cov=q.T@q/len(q)-np.outer(mu,mu)
    std=np.sqrt(np.sum((cov@chart[1:])*chart[1:]))
    chart/=std
    return x,good,chart
@lru_cache(maxsize=8)
def sampled(s,t):
    x,good,f=inputs(s,t)
    ids,bank=radio(s);ok=np.flatnonzero(good&(ids>0))
    keys=np.random.default_rng(48).choice(ok,size=SAMPLE,replace=False)
    counts=np.bincount(ids[ok],minlength=len(bank))
    direction=unit(counts@bank)
    # Remove the descriptor shared by the scene, independent of vocabulary.
    tangent=bank-np.outer(bank@direction,direction)
    xx=torch.tensor((f[0]+x[keys]@f[1:]).astype('f4'),device=D)
    yy=torch.tensor(tangent.astype('f4'),device=D)
    ii=torch.tensor(ids[keys].astype('i8'),device=D)
    return xx,yy,ii
def fit_shared(t,source):
    # Samples have identical mass per scene. No point of the held environment is accessed.
    torch.manual_seed(307)
    chunks=[sampled(s,t)for s in source]
    X=torch.cat([a for a,b,c in chunks]);Y=torch.cat([b for a,b,c in chunks])
    k=chunks[0][1].shape[0]
    ids=torch.cat([c+i*k for i,(a,b,c)in enumerate(chunks)])
    count=torch.bincount(ids,minlength=len(Y)).float()
    C=Y.T@(Y*count[:,None])/len(X)
    e,U=torch.linalg.eigh(C)
    P=Y@U[:,-rank:]*(rank/e.sum()).sqrt()
    dim=X.shape[1];Net=nn.Sequential(nn.Linear(dim,H),nn.ReLU(),nn.Linear(H,rank)).to(D)
    opt=torch.optim.AdamW(Net.parameters(),lr=.005,weight_decay=.01)
    q=X*dim**.5
    for j in range(STEPS):
        if j==int(STEPS*.75):
            for g in opt.param_groups:g['lr']=.0015
        b=torch.randint(len(X),(BATCH,),device=D)
        loss=F.mse_loss(Net(q[b]),P[ids[b]])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():
        W=torch.cat([Net[0].bias[None],Net[0].weight.T*dim**.5])
        total=dim+1+H
        A=torch.zeros((total,total),dtype=torch.float64,device=D)
        bins=torch.zeros((len(Y),total),dtype=torch.float64,device=D)
        for rows in torch.arange(len(X),device=D).split(8192):
            z=X[rows]
            a=torch.column_stack((torch.ones_like(z[:,:1]),z,F.relu(z@W[1:]+W[0]))).double()
            A+=a.T@a
            bins.index_add_(0,ids[rows],a)
        B=bins.T@Y.double()
        # Match the output fit to the local model and regularize every direction.
        A.diagonal()[1:]+=A.diagonal()[1:].clamp_min(1.e-10)*(total-1)/1536.
        w=torch.linalg.solve(A,B)
        v=torch.linalg.solve(A[:dim+1,:dim+1],B[:dim+1])
        return W.cpu().numpy(),w.cpu().numpy(),v.cpu().numpy()
def run(t,rows):
    for g in dict.fromkeys(group(s)for s in SC):
        targets=[s for s in SC if group(s)==g]
        tr=[s for s in SC if s not in targets]
        assert not set(targets)&set(tr) and all(group(s)!=g for s in tr)
        A,B,L=fit_shared(t,tr)
        for s in targets:
            # The only held data used here are unlabeled, frozen input descriptors.
            F=inputs(s,t)[2];f=np.column_stack((np.eye(33)[:,0],F))
            W=f@A;Q=np.vstack((f@B[:len(f[0])],B[len(f[0]):]))
            lin=f@L
            key=s+'-'+t+'.bin'
            p=mpack(W,Q);b=pack(lin)
            (OUT/key).write_bytes(p);(OUT/'linear'/key).write_bytes(b)
            rows.append(dict(teacher=t,scene=s,environment=g,train=' '.join(tr),n_scene=SAMPLE,common_hash=sha(A.astype('f4').tobytes()+B.astype('f4').tobytes()),held_PCA=sha(F),mlp=sha(p),linear=sha(b)))
        print(t,g,'held',targets,'train',tr,flush=True)
    inputs.cache_clear();sampled.cache_clear()
    if D=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':
    rows=[]
    for t in sys.argv[1:]or TE:
        run(t,rows)
        csvout({'sam1u':'up_cross_folds','radio':'radio_cross_folds'}.get(t,'cross_folds'),rows)
    if D=='cuda':print('peak allocated bytes',torch.cuda.max_memory_allocated())
