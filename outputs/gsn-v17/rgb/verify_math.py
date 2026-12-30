"""CPU numerical tests of the ridge leave-one-out identity and RGB SH ordering."""
from directional import *
from utils.math import eval_sh

def reference():
    rng=np.random.default_rng(1729)
    n,v=251,19
    w=rng.lognormal(0.,1.,(n,v))
    w[rng.random(w.shape)<.4]=0
    w[:,:2]=1
    e=rng.normal(0,.03,(n,v,3))
    u=rng.normal(size=(n,v,3));u/=np.linalg.norm(u,axis=2,keepdims=True)
    U=torch.tensor(u,dtype=torch.float64);E=torch.tensor(e,dtype=torch.float64)
    W=torch.tensor(w/w.sum(1,keepdims=True),dtype=torch.float64)
    mu=vm(W,U);dc=vm(W,E)
    q=U-mu[:,None];r=E-dc[:,None]
    H=torch.einsum('nv,nva,nvb->nab',W,q,q)
    lam=W.square().sum(1)
    inv=inv3(H+lam[:,None,None]*torch.eye(3))
    cross=torch.einsum('nv,nva,nvb->nab',W,q,r)
    B=inv@cross
    f=SimpleNamespace(dc=dc,B=B,mu=mu)
    c,L=appearance(f,torch.ones(n,2,dtype=torch.float64))
    # Verify the actual real SH color convention for order 1.
    sh=torch.cat([c[:,None],L],1).transpose(1,2)
    y0=eval_sh(1,sh,U[:,0])
    err_sh=float((dc+vm(q[:,0],B)-y0).abs().max())
    max_err=0
    for j in range(v):
        s=q[:,j];z=E[:,j]
        h=W[:,j:j+1]*(1+(mv(inv,s)*s).sum(1,keepdim=True))
        pred=(dc+vm(s,B)-h*z)/(1-h)
        ww=w/w.sum(1,keepdims=True)
        ww[:,j]=0
        A=np.concatenate([np.ones((n,v,1)),u],2)
        lhs=np.einsum('nv,nva,nvb->nab',ww,A,A)
        rhs=np.einsum('nv,nva,nvb->nab',ww,A,e)
        lhs[:,1:,1:]+=lam.numpy()[:,None,None]*np.eye(3)
        params=np.linalg.solve(lhs,rhs)
        direct=np.einsum('na,nab->nb',A[:,j],params)
        max_err=max(max_err,abs(direct-pred.numpy()).max())
    assert err_sh<1e-12 and max_err<1e-12
    # Check the vectorized box solution against an independent bounded solver.
    from scipy.optimize import lsq_linear
    A=rng.normal(size=(n,6,2));b=rng.normal(size=(n,6))
    G=A.transpose(0,2,1)@A;p=(A*b[:,:,None]).sum(1)
    g=torch.tensor(G[:,[0,1,0],[0,1,1]])
    param=solve(g,torch.tensor(p)).numpy()
    ref=np.array([lsq_linear(aa,bb,bounds=(0.,1.),method='bvls').x for aa,bb in zip(A,b)])
    err_box=float(abs(param-ref).max())
    assert err_box<1e-12
    print(json.dumps(dict(real_sh_max_abs=err_sh,box_max_abs=err_box,loo_max_abs=max_err,synthetic_rows=n,view_count=v,precision='fp64'),indent=1))
if __name__=='__main__':reference()
