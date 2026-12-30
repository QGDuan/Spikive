from field18 import *
def pilot(sc,t,d):
    tic=time.monotonic();m,h,x,ref,y0=field(sc,t)
    assert not d.held
    test=d.train[::5];train=[v for v in d.train if v not in test]
    M=torch.zeros_like(m._xyz[:,:1]);M2=M.clone()
    methods=['rgb','joint','low']
    N=torch.zeros((len(m._xyz),len(methods),3),device='cuda')
    V=torch.zeros_like(N[:,:,:1]);A=V.clone()
    for v in train:
        with torch.no_grad(): y=rgb(d,m,v).clamp(0,1)
        e=d.gt[v]-y
        low=F.conv2d(F.pad(e[None],(5,5,5,5),mode='reflect'),d.window,groups=3)[0]
        ds=[e,gradient(y,d.gt[v],d),low]
        mass=adjoint(d,m,v,torch.ones_like(y))[:,:1]
        M+=mass;M2+=mass.square()
        for j,dx in enumerate(ds):
            a=adjoint(d,m,v,dx)
            N[:,j]+=a;V[:,j]+=a.square().sum(1,keepdim=True);A[:,j]+=a.norm(dim=1,keepdim=True)
    delta=N/M[:,None].clamp_min(1e-10)
    Z=N.square().sum(2,keepdim=True);w=(1-V/Z.clamp_min(1e-15)).clamp(0,1)
    q=Z.sqrt()/A.clamp_min(1e-10)
    m0=m._features_dc[:,0].clone()
    rows=[]
    @torch.no_grad()
    def check(name,proposal):
        m._features_dc[:,0].copy_(m0+proposal/C0)
        a=torch.stack([view(rgb(d,m,v),d.gt[v],d)for v in test]).mean(0)
        rows.append(dict(scene=sc,teacher=t,mode=name,**dict(zip(['psnr','ssim','mae','edge'],a.cpu().tolist()))))
    check('base',0.)
    for j,k in enumerate(methods):
        check(k,delta[:,j]);check(k+'_snr',delta[:,j]*w[:,j])
        check(k+'_ratio',delta[:,j]*q[:,j].square())
        check(k+'_tiny',delta[:,j]*q[:,j].square()*.25)
    ps=[(r['mode'],*(round((r[k]-rows[0][k])*m,2) for k,m in zip(['psnr','ssim','mae','edge'],[1000,100000,1000000,1000000]))) for r in rows]
    print(sc,ps,round(time.monotonic()-tic,2),flush=True)
    return rows
if __name__=='__main__':
    driver=session();rows=[]
    for sc in SCENES:
        d=load_views(sc);rows.extend(pilot(sc,'sam1',d))
        dump(HERE/'metrics/pilot.csv',rows)
        del d;gc.collect();torch.cuda.empty_cache()
