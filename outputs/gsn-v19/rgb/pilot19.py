from common19 import *
def low(x):
    return F.avg_pool2d(x,3,1,1,count_include_pad=False)
def packet(m,d,v):
    op=render(d.cam[v],m,d.pipe,d.bg)
    y0=op['render']
    y=y0.clamp(0,1)
    a=op['rend_alpha']
    c=(eval_sh(3,m.get_features.transpose(1,2),direction(d,m,v))+.5).clamp_min(0)
    m2=rgb(d,m,v,c.square())
    rms=(a*m2-y0.square()).clamp(0,.25).mean(0,keepdim=True).sqrt()
    f=low(y)
    z=f-y
    g=low(f)-f
    p=y.mean(0,keepdim=True)-y
    q=low(p)-p
    contrast=(low(y*y)-f*f).clamp_min(0).mean(0,keepdim=True).sqrt()
    soft=(1.-op['rend_normal'].norm(dim=0,keepdim=True)).clamp(0,1)
    hole=(1.-a)
    basis=[z,g,q]
    for j in (contrast,rms,soft,hole):
        basis.extend([z*j,g*j])
    basis.extend([hole*y,low(a).expand_as(y)-a,(low(rms)-rms).expand_as(y)])
    return y,torch.stack(basis)
def fit(p,q):
    diag=p.diag()
    return torch.linalg.solve(p+torch.diag(.001*diag+1e-9),q)
@torch.no_grad()
def run(m,d,train,valid):
    p=0;q=0
    for v in train:
        y,u=packet(m,d,v)
        x=u.flatten(1)
        p+=x@x.T;q+=x@(d.gt[v]-y).flatten()
    w=fit(p,q)
    print('weights',w.tolist(),flush=True)
    for v in valid:
        y,u=packet(m,d,v);z=u[0]
        yield v,'R18',y
        yield v,'blur',y+z*.125
        yield v,'sharp',y-z*.125
        yield v,'global',y+z*q[0]/p[0,0]
        yield v,'freq',y+(u[:3]*fit(p[:3,:3],q[:3])[:,None,None,None]).sum(0)
        yield v,'optics',y+(u*w[:,None,None,None]).sum(0)
if __name__=='__main__':pilot('pilot19',run)
