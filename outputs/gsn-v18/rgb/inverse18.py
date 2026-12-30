"""Transfer a family optical perturbation into the DC coefficient column-space."""
from family import *
import optical_kernel
from utils.math import eval_sh
def pix(q):
    return q.permute(1,2,0).reshape(-1,3).contiguous()
def raster(q,v):
    return q.view(*v.shape[1:],3).permute(2,0,1).contiguous()
def mapping(sc,t,m):
    parent=np.load(R.parent/f'ply/{sc}/{t}.parent.npy')
    n=int(parent.max())+1
    assert np.array_equal(parent[:n],np.arange(n))
    sib=np.r_[parent[n:],np.arange(n,len(parent))]
    assert len(np.unique(sib))==len(sib)
    rows=torch.tensor(sib,device='cuda',dtype=torch.long)
    ids=torch.full((len(parent),),-1,device='cuda',dtype=torch.int32)
    ids[rows]=torch.arange(len(rows),device='cuda',dtype=torch.int32)
    return rows,ids

def relative(x,y):
    return (x-y).norm()/y.norm().clamp_min(1e-15)

def collect(sc,t,m,d,views,trace,mat):
    assert not d.held and set(views)<=set(d.train)
    rows,ids=mapping(sc,t,m)
    M=len(rows)
    before=m._xyz.clone()
    reset=merge(m,sc,t)
    with torch.no_grad(): target={v:rgb(d,m,v).clamp(0.,1.) for v in views}
    reset()
    assert torch.equal(before,m._xyz)
    paths={};data={};diag=torch.zeros((M,3),device='cuda')
    bvec=diag.clone();D2=diag.clone();D1=diag.clone();info={}
    for v in views:
        y,pa=trace(ids,d,m,v)
        pts=d.cam[v].camera_center
        x=m._xyz[rows]-pts
        h=F.normalize(x,dim=1)
        out=eval_sh(3,m.get_features[rows].transpose(1,2),h)+.5
        pos=(out>=0).float()
        e=pix(target.pop(v)-y.clamp(0.,1.))
        q=mat(pa,e,M,3)
        wt=q[:,1:2]*pos
        bvec+=mat(pa,e,M,2)*pos
        diag+=wt;D2+=wt.square();D1+=q[:,0:1]*pos
        paths[v]=pa;data[v]=(y,e,pos)
        if v==views[0]:
            with torch.no_grad():
                test=torch.zeros_like(m._xyz)
                test[rows]=out.clamp_min(0.)
                z=rgb(d,m,v,test)
                raw=rgb(d,m,v)
                info.update(rgb_original=float(relative(y,raw)),projection=float(relative(mat(pa,test[rows],len(e),1),pix(z))))
            g=adjoint(d,m,v,raster(e,y))
            info['transpose']=float(relative(mat(pa,e,M,2),g[rows]))
            assert max(info.values())<1.e-4,info
    info['nnz']=sum(map(len,paths.values()))
    lam=D2/diag.clamp_min(1.e-20)+(1./255)**2
    return SimpleNamespace(rows=rows,M=M,data=data,paths=paths,b=bvec,diag=diag,lam=lam,mass=D1,info=info)

def cg(p,mat,steps=(1,3,6)):
    def product(x):
        q=p.lam*x
        for v,pa in p.paths.items():
            y,e,pos=p.data[v]
            z=mat(pa,(pos*x).contiguous(),len(e),1)
            q+=mat(pa,z,p.M,2)*pos
        return q
    D=p.lam+p.diag
    r=p.b.clone();z=r/D;x=torch.zeros_like(r);s=z.clone();out={}
    scores=[]
    for i in range(1,max(steps)+1):
        h=product(s)
        rho=(r*z).sum()
        a=rho/(s*h).sum().clamp_min(1e-20)
        x+=a*s;r-=a*h
        z=r/D
        beta=(r*z).sum()/rho.clamp_min(1e-20)
        s=z+beta*s
        if i in steps: out[i]=x.clone()
        scores.append(float(r.norm()/p.b.norm().clamp_min(1e-15)))
    assert torch.isfinite(x).all()
    return out,scores

def calibrate18(d,p,mat,x):
    pooled=torch.zeros_like(x)
    for v,pa in p.paths.items():
        y,e,pos=p.data[v]
        z=mat(pa,(pos*x).contiguous(),len(e),1)
        r=pix(d.gt[v]-y.clamp(0,1))
        terms=torch.stack([(r*z).sum(1),z.square().sum(1),(e*z).sum(1)],1).contiguous()
        pooled+=mat(pa,terms,p.M,2)
    a,c,b=pooled.unbind(1)
    center=(a.mean()/c.mean().clamp_min(1.e-20)).clamp(0.,1.)
    return ((a+center*c.mean())/(c+c.mean()).clamp_min(1.e-20)).clamp(0,1)[:,None]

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
    prop,trace_curve=cg(p,mat)
    for j,x in prop.items():
        check('K'+str(j),x)
    w=calibrate18(d,p,mat,x)
    check('K6w',x*w)
    check('K6h',x*.5)
    ps=[(r['mode'],*(round((r[k]-rows[0][k])*m,2) for k,m in zip(['psnr','ssim','mae','edge'],[1000,100000,1000000,1000000]))) for r in rows]
    print(sc,ps,p.info,trace_curve,round(time.monotonic()-tic,2),torch.cuda.max_memory_reserved()//2**20,flush=True)
    return rows
if __name__=='__main__':
    driver=session();rows=[];trace,mat=optical_kernel.load()
    for sc in SCENES:
        d=load_views(sc);rows.extend(pilot(sc,'sam1',d,trace,mat))
        dump(HERE/'metrics/inverse.csv',rows)
        del d;gc.collect();torch.cuda.empty_cache()
