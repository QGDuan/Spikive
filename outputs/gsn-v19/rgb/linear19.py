from neural19 import *
def chroma(x):
    return x-x.mean(dim=-1,keepdim=True)
def statistics(m,d,train):
    assert not d.held and set(train)<=set(d.train)
    n=len(m._xyz)
    M=torch.zeros_like(m._xyz[:,:1]);V=M.clone()
    first=torch.zeros_like(m._xyz);fine=first.clone();coarse=fine.clone();G=fine.clone();a=fine.clone()
    y0={}
    for v in train:
        with torch.no_grad():
            y=rgb(d,m,v)
            y0[v]=y.clamp(0,1)
            c=(eval_sh(3,m.get_features.transpose(1,2),direction(d,m,v))+.5).clamp_min(0)
            z=low(y0[v]);co=low(z)
        w=adjoint(d,m,v,torch.ones_like(y))[:,:1].contiguous()
        M+=w;V+=w.square()
        G+=adjoint(d,m,v,y)-w*c
        fine+=adjoint(d,m,v,z-y0[v]);coarse+=adjoint(d,m,v,co-z)
        a+=w*c
    M.clamp_min_(1e-10)
    b1=fine/M;b2=coarse/M
    zz=G/M
    return y0,torch.stack([b1,chroma(b1),b2,chroma(b2),zz,chroma(zz)]),a/M,(V/M.square().clamp_min(1e-16)).clamp(0,1)
def linear(m,d,train):
    y0,b,c,lev=statistics(m,d,train)
    N=len(b);K=torch.zeros(N,N,device='cuda');q=torch.zeros(N,device='cuda')
    with torch.no_grad():
        for v in train:
            k=torch.stack([rgb(d,m,v,x.contiguous()) for x in b]).flatten(1)
            K+=k@k.T;q+=k@(d.gt[v]-y0[v]).flatten()
        w=torch.linalg.solve(K+.3*torch.diag(K.diag()+1e-8),q)
    return (w[:,None,None]*b).sum(0),w,b,c,lev
def dev(m,d,train,valid):
    step,w,b,c,lev=linear(m,d,train)
    print('fit',w.tolist(),flush=True)
    with torch.no_grad():
        y0=m._features_dc[:,0].clone()
        for mode,x in [('R18',0.),('fixed',b[1]*.35),('blend',b[4]*.05),('color',b[5]*.15),('transfer',step),('half',.5*step)]:
            m._features_dc[:,0].copy_(y0+x/C0)
            for v in valid:
                yield v,mode,rgb(d,m,v)
if __name__=='__main__':pilot('linear19',dev)
