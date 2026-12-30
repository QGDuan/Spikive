"""Physical split-family consistency on the current branch, without an old teacher or point cloud."""
from field18 import *
@torch.no_grad()
def merge(m,s,t):
    parent=np.load(R.parent/f'ply/{s}/{t}.parent.npy')
    n=int(parent.max())+1
    assert np.array_equal(parent[:n],np.arange(n))
    ids=torch.as_tensor(parent[n:],device='cuda',dtype=torch.long)
    assert ids.unique().numel()==len(ids)>0
    q=m._rotation[ids]
    frame=build_rotation(q)
    size=.5*(m.get_scaling[ids]+m.get_scaling[n:])
    rel=m._xyz[n:]-m._xyz[ids]
    r=vm(rel,frame)[:,:2]/size
    r2=r.square()
    b=m.get_opacity[n:]+m.get_opacity[ids]
    f=m.get_opacity[n:]/b
    overlap=b*f*(1-f)*.5*(-r2.sum(1,keepdim=True)*.25).exp()
    mu=(f-overlap*.5)/(1-overlap)
    width=(((1+f*r2-overlap*(.5+r2/4))/(1-overlap)-mu.square()*r2).clamp_min(1e-8)).sqrt()
    a=b*(1-overlap)/width.prod(1,keepdim=True)
    assert torch.isfinite(a).all()
    save={}
    for key in ('_xyz','_scaling','_opacity','_features_dc','_features_rest'):
        p=getattr(m,key)
        save[key]=(p[ids].clone(),p[n:].clone())
    m._xyz[ids]+=mu*rel
    m._scaling[ids]=(size*width).log()
    m._opacity[ids]=a.clamp(1e-6,1.-1.e-6).logit()
    m._opacity[n:]=-100.
    for p in (m._features_dc,m._features_rest):
        p[ids]+=mu[:,:,None]*(p[n:]-p[ids])
    def reset():
        with torch.no_grad():
            for key,(old,suffix) in save.items():
                p=getattr(m,key)
                p[ids]=old;p[n:]=suffix
    return reset

def pilot(sc,t,d):
    tic=time.monotonic();m,h,x,ref,y0=field(sc,t)
    test=d.train[::5];train=[v for v in d.train if v not in test]
    m0=m._features_dc[:,0].clone();rows=[]
    @torch.no_grad()
    def check(name):
        a=torch.stack([view(rgb(d,m,v),d.gt[v],d)for v in test]).mean(0)
        rows.append(dict(scene=sc,teacher=t,mode=name,**dict(zip(['psnr','ssim','mae','edge'],a.cpu().tolist()))))
    check('base'); reset=merge(m,sc,t);check('merged')
    with torch.no_grad(): target={v:rgb(d,m,v).clamp(0,1) for v in train}
    reset()
    assert np.array_equal(matrix(x,m),y0)
    N=torch.zeros_like(m0);M=N[:,:1].clone()
    for v in train:
        with torch.no_grad():e=target[v]-rgb(d,m,v).clamp(0,1)
        N+=adjoint(d,m,v,e)
        M+=adjoint(d,m,v,torch.ones_like(e))[:,:1]
    a=N/M.clamp_min(1e-10)
    for name,g in [('half',.5),('unit',1),('twice',2),('quad',4)]:
        m._features_dc[:,0].copy_(m0+a*g/C0)
        check(name)
    ps=[(r['mode'],*(round((r[k]-rows[0][k])*m,2) for k,m in zip(['psnr','ssim','mae','edge'],[1000,100000,1000000,1000000]))) for r in rows]
    print(sc,ps,round(time.monotonic()-tic,2),flush=True)
    return rows
if __name__=='__main__':
    driver=session();rows=[]
    for sc in SCENES:
        d=load_views(sc);rows.extend(pilot(sc,'sam1',d))
        dump(HERE/'metrics/family.csv',rows)
        del d;gc.collect();torch.cuda.empty_cache()
