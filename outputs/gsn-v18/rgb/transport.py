"""Cross-validated DC update with explicit measures of camera transfer."""
from field18 import *
def fields(d,m,views):
    assert not d.held
    M=torch.zeros_like(m._xyz[:,:1])
    # Channels are low-order color and perceptual response.
    B=torch.zeros((len(m._xyz),2,3),device=M.device)
    data={}
    for v in views:
        with torch.no_grad(): y=rgb(d,m,v).clamp(0,1)
        r=d.gt[v]-y
        j=gradient(y,d.gt[v],d)
        m0=adjoint(d,m,v,torch.ones_like(y))[:,:1].contiguous()
        q0=adjoint(d,m,v,r)
        q1=adjoint(d,m,v,j)
        z=torch.stack([q0,q1],dim=1)
        M+=m0;B+=z;data[v]=(y,j,m0,z)
    return M,B,data

def paired(d,m,views,M,B,data):
    G=torch.zeros_like(m._xyz);P=G.clone();S=G.clone();lev=G[:,:1].clone()
    M=M.clamp_min(1e-10)
    full=B/M[:,:,None]
    for v in views:
        y,j,m0,z=data[v]
        with torch.no_grad():
            a=m0/M;lev+=a.square()
            rem=(B-z)/M[:,:,None]
            # Two interventions are reapplied without this camera's contribution.
            b,c=(rgb(d,m,v,p.contiguous()) for p in rem.unbind(1))
            r=d.gt[v]-y
            rr=torch.stack([(r*b).sum(0),(r*c).sum(0),r.square().sum(0)])
            gg=torch.stack([b.square().sum(0),c.square().sum(0),(b*c).sum(0)])
            jj=torch.stack([(j*b).sum(0),(j*c).sum(0),j.square().sum(0)])
        G+=adjoint(d,m,v,gg);P+=adjoint(d,m,v,rr);S+=adjoint(d,m,v,jj)
    def solve1(p):
        center=solve(G.mean(0,keepdim=True),p.mean(0,keepdim=True))
        lam=G[:,:2].mean(0,keepdim=True)
        g=G.clone();g[:,:2]+=lam
        c=p.clone();c[:,:2]+=lam*center
        return solve(g,c)*(1-lev).clamp(0,1)
    w=solve1(P);u=solve1(S)
    bases=[w,u,.5*(w+u),solve1(.5*(P+S)),torch.minimum(w,u)]
    return [(full*t[:,:,None]).sum(1) for t in bases]

def pilot(sc,t,d):
    tic=time.monotonic();m,h,x,ref,y0=field(sc,t)
    test=d.train[::5];train=[v for v in d.train if v not in test]
    M,B,data=fields(d,m,train)
    updates=paired(d,m,train,M,B,data)
    m0=m._features_dc[:,0].clone();rows=[]
    @torch.no_grad()
    def check(name,proposal):
        m._features_dc[:,0].copy_(m0+proposal/C0)
        a=torch.stack([view(rgb(d,m,v),d.gt[v],d)for v in test]).mean(0)
        rows.append(dict(scene=sc,teacher=t,mode=name,**dict(zip(['psnr','ssim','mae','edge'],a.cpu().tolist()))))
    check('base',0.)
    names=['p','s','ps','total','min']
    for name,update in zip(names,updates):check(name,update)
    ps=[(r['mode'],*(round((r[k]-rows[0][k])*m,2) for k,m in zip(['psnr','ssim','mae','edge'],[1000,100000,1000000,1000000]))) for r in rows]
    print(sc,ps,round(time.monotonic()-tic,2),flush=True)
    return rows
if __name__=='__main__':
    driver=session();rows=[]
    for sc in SCENES:
        d=load_views(sc);rows.extend(pilot(sc,'sam1',d))
        dump(HERE/'metrics/transfer.csv',rows)
        del d;gc.collect();torch.cuda.empty_cache()
