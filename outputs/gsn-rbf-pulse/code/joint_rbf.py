"""Joint least squares on the actual 45D continuous basis. Additional 3rd split check."""
from field_rbf import *
def ridge(D,truth,L):
    # penalize angular oscillation; per-channel information scaled ridge
    m=(L+1)**2
    X=D.flatten(2);G=X.transpose(1,2)@X
    power=G.diagonal(dim1=1,dim2=2).reshape(len(D),5,m).mean(dim=2)
    ell=torch.arange(m,device=D.device).sqrt().floor()
    lamb=.0005+(power[:,:,None]*(.001+.0015*ell*(ell+1)))
    G.diagonal(dim1=1,dim2=2).add_(lamb.flatten(1))
    y=X.transpose(1,2)@truth.float()[:,:,None]
    C,info=torch.linalg.solve_ex(G,y)
    return C.reshape(len(D),5,m)
@torch.no_grad()
def joint(sc,count=8192,bs=256):
    start=time.perf_counter()
    C=Context(sc);n=C.n
    x=torch.as_tensor(np.load(OLD/'models'/f'{sc}.npz')['xyz'],device='cuda')
    j=np.sort(np.random.default_rng(97).choice(n,min(n,count),replace=False))
    tables=list(index(C,j));J=torch.as_tensor(j,device=x.device)
    split=torch.arange(n,device=x.device).split(bs)
    prev=np.load(OUT/'models'/f'{sc}_split.npz')
    rad=torch.as_tensor(prev['r'],device='cuda')
    ca=[];ia=[]
    for i,s in enumerate(split):
        truth=teacher(tables,s,J)
        v=x[J][None]-x[s,None];d=v.norm(dim=2)
        u=d/rad[s]
        g=kernel(u)*(envelope(u)*(d>1.e-8))[:,:,None]
        design=g[:,:,:,None]*sh(unit(v),2)[:,:,None,:]
        ca.append(ridge(design,truth,2).half().cpu().numpy())
        ia.append(ridge(g[:,:,:,None],truth,0).squeeze(2).half().cpu().numpy())
        if i==12:print(sc,'projected total',round((time.perf_counter()-start)*len(split)/13,1),flush=True)
    c=np.concatenate(ca);a=np.concatenate(ia)
    assert np.isfinite(c).all() and np.isfinite(a).all()
    np.savez(OUT/'models'/f'{sc}_field.npz',r=prev['r'],p=prev['p'],c=c,iso=a)
    fit_time=time.perf_counter()-start
    c=torch.as_tensor(c,device=x.device,dtype=torch.float32)
    a=torch.as_tensor(a,device=x.device,dtype=torch.float32)
    q=np.setdiff1d(np.arange(n),j)
    j2=np.sort(np.random.default_rng(79).choice(q,min(len(q),count),replace=False))
    j3=np.sort(np.random.default_rng(392).choice(np.setdiff1d(q,j2),count,replace=False))
    data=dict(scene=sc,n=n,train_n=len(j),val_n=len(j2),test_n=len(j3),fit_s=fit_time)
    for h,idx in enumerate((j2,j3)):
        tables=list(index(C,idx));J=torch.as_tensor(idx,device=x.device)
        acc=[]
        for s in torch.arange(n,device=x.device).split(768):
            y=teacher(tables,s,J)
            v=x[J][None]-x[s,None]
            d=v.norm(dim=2);u=d/rad[s]
            e=envelope(u)*(d>1.e-8)
            g=kernel(u)
            val=[y.sum(1)]
            for prob in (predict(c[s],sh(unit(v),2),g,e),(g*a[s][:,None,:]).sum(2)*e):
                ok=prob>=.5
                val.extend([(y&ok).sum(1),(y|ok).sum(1),ok.sum(1)])
            acc.append(torch.stack(val,1).cpu().numpy().astype('u2'))
        val=np.concatenate(acc)
        tag=['holdout','test'][h]
        np.save(OUT/'metrics'/f'{sc}_{tag}.npy',val)
        y,tp,un,npred,t0,u0,n0=val.sum(0)
        data.update({tag+'_'+k:v for k,v in dict(teacher=y,tp=tp,union=un,iou=tp/un,radial_iou=t0/u0,precision=tp/npred,recall=tp/y).items()})
    data['validate_s']=time.perf_counter()-start-fit_time
    return data
if __name__=='__main__':
    res=[]
    for sc in sys.argv[1:] or SCENES:
        r=joint(sc);res.append(r);print(r,flush=True)
        with (OUT/'metrics/joint.csv').open('w') as f:
            w=csv.DictWriter(f,list(r));w.writeheader();w.writerows(res)
