"""CPU differential invariants. No user scene, annotation or GPU is required."""
import torch
from render9_train import ROOT,atomic_rows,align_step,direction_loss,semantic_loss

torch.set_num_threads(1)
torch.manual_seed(24)

def run():
    seen=[]
    def verify(test,x,limit):
        v=float(x.detach())
        seen.append(dict(test=test,error=v,bound=limit,passed=int(0<=v<=limit)))
        assert 0<=v<=limit,(test,v)
    # Check degree-one and degree-two Euler derivatives on a ray of 9 weights.
    w=torch.rand(9,3000,dtype=torch.float64)
    w=w/w.sum(0);w.requires_grad_(True)
    phi=torch.rand_like(w)*2
    uv=torch.nn.functional.normalize(torch.randn(9,3000,32,dtype=w.dtype),dim=-1)
    A=w.sum(0);D=(w*phi).sum(0)
    C=sum(w[i]*w[j]*phi[i]*(1.-(uv[i]*uv[j]).sum(-1))for i in range(9)for j in range(i))
    out=dict(rend_alpha=A,rend_fgt_dist=D,rend_fcf_dist=C)
    x=torch.autograd.grad(semantic_loss(out,False),w,retain_graph=True)[0]
    t=torch.autograd.grad(semantic_loss(out,True),w)[0]
    verify('fg_raw_scaling',((x*w).sum(0)*A.numel()/.025-(D+2*C)).abs().max(),1.e-11)
    verify('fg_conditional_scaling',((t*w).sum(0)*A.numel()/.025).abs().max(),1.e-11)
    # Include many invisible and missing-teacher cases.
    Z=torch.randn(32,64,64,dtype=w.dtype);Z[:,0]=0.
    U=torch.randn_like(Z);U[:,:,0]=0.
    Z.requires_grad_(True)
    s=torch.autograd.grad(direction_loss(dict(frozen_render=Z,semantic=U)),Z)[0]*4096/.025
    verify('tangent_radial',(s*Z).sum(0).abs().max(),1.e-12)
    verify('missing_receiver',s[:,0].abs().max(),0.)
    verify('missing_teacher',s[:,:,0].abs().max(),0.)
    verify('tangent_bound',(s.norm(dim=0)-1.).clamp_min(0).max(),0.)
    # Run actual optimizer states, with zero rows and large scale variation.
    for c in [2,3,4]:
        p=torch.zeros(4096,c,dtype=w.dtype)
        opt=torch.optim.Adam([p],lr=1.,eps=1.e-10)
        worst=torch.zeros(4,dtype=w.dtype)
        dot=lambda a,b:(a*b).sum(1)
        for n in range(20):
            g=torch.randn_like(p)*torch.logspace(-6,1,len(p),dtype=w.dtype)[:,None]
            g[:16]=0.
            s=torch.randn_like(p);s[:64]=0.
            p.grad=g
            opt.step()
            st=opt.state[p]
            m=st['exp_avg']/(1.-.9**(n+1))
            P=1./((st['exp_avg_sq']/(1.-.999**(n+1))).sqrt()+1.e-10)
            p.zero_()
            align_step(opt,opt.param_groups[0],p,s,n,True)
            d=-p
            inv=dot(d/P,d)
            err=torch.stack([inv-dot(g,d),inv-dot(m,d),-dot(s,d),dot(d,d)-dot(P*m,P*m)])
            worst=torch.maximum(worst,err.max(1).values)
        for name,err in zip(['rgb','moment','semantic','norm'],worst):
            verify(f'adam_{c}d_{name}',err,1.e-11)
    atomic_rows(ROOT/'metrics/render9_sanity.csv',seen)
    print('passed',len(seen))
if __name__=='__main__':run()
