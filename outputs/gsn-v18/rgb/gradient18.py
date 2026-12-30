"""Conjugate-gradient projection under the image-and-finite-difference metric."""
from inverse18 import *

def h1(z,y):
    # I + Dx^*Dx + Dy^*Dy on the image, with open boundaries.
    a=z.view(*y.shape[1:],3)
    b=a.clone()
    dx=a[:,1:]-a[:,:-1]
    dy=a[1:]-a[:-1]
    b[:,1:]+=dx;b[:,:-1]-=dx
    b[1:]+=dy;b[:-1]-=dy
    return b.view(-1,3)

def solve(p,mat,steps=(6,12),edge=True,reduce=True):
    def op(x):
        q=lam*x if x is not None else torch.zeros_like(p.diag)
        for v,pa in p.paths.items():
            y,e,pos=p.data[v]
            f=e if x is None else mat(pa,(pos*x).contiguous(),len(e),1)
            if edge:f=h1(f,y)
            q+=mat(pa,f,p.M,2)*pos
        return q
    eps=(1./255)**2
    lam=(p.lam-eps).square()/p.diag.clamp_min(1.e-20)+eps if reduce else p.lam
    D=lam+(5 if edge else 1)*p.diag
    r=op(None)if edge else p.b.clone()
    norm=r.norm().clamp_min(1.e-15)
    z=r/D;x=torch.zeros_like(r);s=z.clone();out={};scores=[]
    for i in range(1,max(steps)+1):
        h=op(s)
        rho=(r*z).sum()
        a=rho/(s*h).sum().clamp_min(1e-20)
        x+=a*s;r-=a*h
        z=r/D
        beta=(r*z).sum()/rho.clamp_min(1e-20)
        s=z+beta*s
        if i in steps:out[i]=x.clone()
        scores.append(float(r.norm()/norm))
    assert torch.isfinite(x).all()
    return out,scores

def pilot(sc,t,d,trace,mat):
    tic=time.monotonic();m,h,x,ref,y0=field(sc,t)
    test=d.train[::5];train=[v for v in d.train if v not in test]
    m0=m._features_dc[:,0].clone();rows=[]
    p=collect(sc,t,m,d,train,trace,mat)
    @torch.no_grad()
    def check(name,step):
        m._features_dc[p.rows,0]=m0[p.rows]+step/C0
        a=torch.stack([view(rgb(d,m,v),d.gt[v],d)for v in test]).mean(0)
        rows.append(dict(scene=sc,teacher=t,mode=name,**dict(zip(['psnr','ssim','mae','edge'],a.cpu().tolist()))))
    check('base',0.)
    for k,edge,reduce in [('L',False,True),('E',True,False),('EC',True,True)]:
        prop,trace_curve=solve(p,mat,steps=(6,12,18),edge=edge,reduce=reduce)
        for j,x in prop.items():
            check(k+str(j),x)
        check(k+'18h',x*.5)
    ps=[(r['mode'],*(round((r[k]-rows[0][k])*m,2) for k,m in zip(['psnr','ssim','mae','edge'],[1000,100000,1000000,1000000]))) for r in rows]
    print(sc,ps,p.info,round(time.monotonic()-tic,2),torch.cuda.max_memory_reserved()//2**20,flush=True)
    return rows

if __name__=='__main__':
    driver=session();rows=[];trace,mat=optical_kernel.load()
    for sc in SCENES:
        d=load_views(sc);rows.extend(pilot(sc,'sam1',d,trace,mat))
        dump(HERE/'metrics/gradient.csv',rows)
        del d;gc.collect();torch.cuda.empty_cache()
