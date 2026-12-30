"""Unit controls distinguish scale from shape, and moments from saturated gains."""
from learn18 import *
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    w=torch.tensor([[1.,.25,.5],[.5,1.,.75],[.15,.2,1.]])
    m=torch.tensor([1.,5.,3.])
    k=address_kernel(w,m)
    assert torch.allclose(k.diagonal(),torch.ones(3))
    assert torch.allclose(k,k.T) and torch.linalg.eigvalsh(k).min()>-1.e-6
    d=torch.tensor([2,0,1])
    assert torch.allclose(address_kernel(w[d][:,d],m[d]),k[d][:,d])
    # Duplicate a code, halving its mass. Expected scale and shape are invariant.
    d=torch.tensor([0,1,2,2]); masses=m[d];masses[2:]*=.5
    assert torch.allclose(address_kernel(w[d][:,d],masses),k[d][:,d])
    # Same row shape with mass ratio 2 gives 2*sqrt(2)/(2+1).
    w1=torch.tensor([[.25,.5],[.125,.25]])
    y=address_kernel(w1,torch.ones(2))
    assert abs(float(y[0,1])-2*np.sqrt(.5)/1.5)<1.e-6
    # Analytic score of the constrained least-squares continuation.
    g=torch.Generator().manual_seed(512)
    u=torch.rand((4,6,6),generator=g)
    for a in u:a.fill_diagonal_(1)
    v=u.square()+.3*u*(1-u)
    center=F.normalize(torch.randn((6,32),generator=g))
    mass=torch.arange(1,7,dtype=torch.float)
    beta,_=calibrate(u,v,mass,center)
    def objective(b):
        val=0.
        for i in range(4):
            a=(u.sum(0)-u[i])/3
            s=(v.sum(0)-v[i])/3
            p,step,*_=spread(a,s,mass,center)
            fit=p+b*step
            residual=(u[i]*fit.square()-2*v[i]*fit)@mass
            pooled=((u[i][None,:]*(p[None,:]+b[:,None]*step[None,:]).square()-
                      2*v[i][None,:]*(p[None,:]+b[:,None]*step[None,:]))@mass).mean(1)
            val=val+residual+pooled
        return val
    best=objective(beta)
    for h in torch.linspace(0,1,65):
        assert torch.all(best<=objective(torch.full_like(beta,h))+1.e-4)
    print('Scale, mass conservation, PSD, row-permutation and beta optimum checks passed.')
if __name__=='__main__':main()
