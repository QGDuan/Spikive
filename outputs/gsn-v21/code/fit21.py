"""Independent local learning of the release potential and the soma.
The observation process sees silent as well as active addresses. Fit one
shared logistic potential twice, once before and once after local evidence."""
from state import *
from scipy.special import expit,logit
from scipy.linalg import solve
def calibrated(y,w,active,how):
    # Orthogonal projection in Bernoulli KL subject to per-stimulus exposure.
    # Preserve ordering. The constraint acts on soft labels, never on query sizes.
    if how=='Raw':return y
    baseline=(active*w).sum(1)
    den=w.sum(1)
    if how=='Contrast':
        pi=(y*w*~active).sum(1)/(w*~active).sum(1).clip(1e-10)
        return ((y-pi[:,None])/(1-pi[:,None]).clip(1e-10)).clip(0,1)
    target=(baseline+.5)/(den+1)*den
    if how in ('Harmonic','Geometric'):
        raw=(w*y).sum(1)
        target=(2*raw*target/(raw+target).clip(1.e-10)if how=='Harmonic' else np.sqrt(raw*target))
    z=logit(y.clip(1e-4,1-1e-4))
    lo,hi=np.full(len(y),-30.),np.full(len(y),30.)
    for _ in range(22):
        mid=(lo+hi)/2
        high=(expit(z+mid[:,None])*w).sum(1)>target
        lo=np.where(high,lo,mid);hi=np.where(high,mid,hi)
    return expit(z+mid[:,None])
def solve_joint(x,h,y,w,code,keep):
    m,k=y.shape
    # Soft targets aggregated exactly at the address branch, including nontouched.
    i=code[None,:]+np.arange(m)[:,None]*K
    counts=np.bincount(i.ravel(),weights=w.ravel(),minlength=m*K)
    labels=np.bincount(i.ravel(),weights=(w*y).ravel(),minlength=m*K)
    permitted=counts>0
    feat=x.shape[-1];dim=feat+h.shape[-1]
    a=np.zeros((int(permitted.sum()),dim),'d');a[:,:feat]=x.reshape(-1,feat)[permitted]
    # One systematically rotated representative per occupied address in the soma branch.
    # Preserve the total inclusion weight, even when there is only one member.
    start,cnt=np.unique(code,return_index=True,return_counts=True)[1:]
    col=start[None,:]+(np.arange(m)[:,None]+np.arange(len(start))[None,:])%cnt[None,:]
    row=np.arange(m)[:,None]
    v=np.concatenate((x[row,code[col]],h[row,col]),axis=-1).reshape(-1,dim)
    bw=(w[row,col]*cnt).ravel();by=y[row,col].ravel()
    good=bw>0
    allx=np.concatenate((a,v[good]))[:,keep].copy(order='C')
    ally=np.r_[labels[permitted]/counts[permitted],by[good]]
    allw=.5*np.r_[counts[permitted],bw[good]]
    allw*=len(allw)/allw.sum()
    beta=np.zeros(len(keep));beta[0]=logit(np.average(ally,weights=allw).clip(1e-5,1-1e-5))
    penalty=np.eye(len(beta));penalty[0,0]=1e-5
    # Globally convergent Newton solve for the convex, ridge-regularized head.
    def obj(z,b):return allw@(np.logaddexp(0.,z)-ally*z)+.5*b@penalty@b
    z=allx@beta;start=obj(z,beta);loss=start
    for step in range(18):
        prob=expit(z);grad=allx.T@(allw*(prob-ally))+penalty@beta
        H=(allx.T*(allw*prob*(1-prob)))@allx+penalty
        d=solve(H,grad,assume_a='pos')
        if grad@d<1.e-6:break
        dz=allx@d;rate=1.
        while rate>1e-7:
            b=beta-rate*d;new=z-rate*dz;f=obj(new,b)
            if f<=loss-1e-4*rate*(grad@d):break
            rate*=.5
        assert f<=loss
        beta=b;z=new;loss=f
    ans=np.zeros(dim);ans[keep]=beta
    # Optimize expected training Jaccard over all observed receivers. Dinkelbach
    # iteration gives the break-even p=J/(1+J). No scene/teacher threshold search.
    def threshold(p,y,w,r=1.):
        den=r*(y@w)
        th=0.
        for it in range(30):
            yes=p>th
            q=(p[yes]@w[yes])/(den+w[yes].sum()+1e-12)
            if abs(q-th)<1e-8:break
            th=q
        return float(logit(np.clip(q,1e-6,.5)))
    p=expit(z)
    n=len(a)
    t=threshold(p[n:],ally[n:],allw[n:])
    eligible=threshold(p[:n],ally[:n],allw[:n],4.)
    return dict(params=ans.tolist(),threshold=t,release=min(t,eligible),initial=start/len(z),
                final=loss/len(z),iterations=step+1,residual=float(np.linalg.norm(grad)/len(z)))
def fit(tag,arms):
    src=L/f'fit/{tag}.npz'
    tic=time.time();path=J/f'models/{tag}.json'
    a=meta(J/f'metrics/fits/{tag}.observations.json')
    with np.load(src)as pack:data={k:pack[k]for k in pack.files}
    assert all(sha(v)==a['digest'][k]for k,v in data.items())
    x,h,code,conf,y,active=data['x'],data['h'],data['code'],data['conf'].astype('d'),data['y'].astype('d'),data['out']>0
    w=data['wt']*(conf/(1+conf))
    w/=w.sum(1,keepdims=True).clip(1)
    assert w.sum()>0
    labels=a['x']+a['h']
    model=dict(scene=a['scene'],teacher=a['teacher'],columns=labels,support_sha=a['support_sha'],feature=meta(J/f'metrics/fits/{tag}.state.json')['feature'],fits={})
    if path.exists():
        prev=meta(path);assert all(model[k]==prev[k]for k in model if k!='fits')
        model['fits']=prev['fits']
    for arm in arms:
        if arm in model['fits']:continue
        spatial=arm.startswith('Radial')
        flavor=arm.removeprefix('Radial')
        zero=['first_wave']
        parts=flavor.split('Z')
        evidence=parts[-1]
        if evidence=='Fixed':zero+=['rank','density','calibration','spread','broad','local']
        if evidence=='Tied':zero+=['direct','delayed','early_fraction']
        if evidence=='Direct':zero+=a['x'][11:19]+['calibration','local','near_fraction','early_fraction','seen']
        if evidence=='NoCam':zero+=['camera','symmetric','echo']
        if evidence=='NoLocal':zero+=a['h']
        keep=[k for k,v in enumerate(labels)if v not in zero]
        q=calibrated(y,w*1e5,active,parts[0])
        if spatial:
            record=meta(J/f'metrics/fits/{tag}.radial.json')
            with np.load(L/f'fit/{tag}.radial.npz')as g:
                u=g['x'];v=g['h'];assert sha(u)==record['x']and sha(v)==record['h']
            x1=np.concatenate((x,u),-1)
            h1=np.concatenate((h,v),-1)
            reorder=list(range(21))+[26,27]+list(range(21,26))+[28,29]
            cols=[j for j,k in enumerate(reorder)if k in keep or (k>=26 and (evidence!='NoLocal' or k<28))]
            fit=solve_joint(x1,h1,q,w,code,cols)
            fit['params']=np.asarray(fit['params'])[np.argsort(reorder)].tolist()
            fit['extra']=['log_radius','support_radius','delta_log_radius','delta_support_radius']
        else:
            fit=solve_joint(x,h,q,w,code,keep)
        model['fits'][arm]=fit
    path.with_suffix('.tmp').write_text(json.dumps(model,ensure_ascii=False,indent=1))
    path.with_suffix('.tmp').replace(path)
    print(tag,round(time.time()-tic,2),list(model['fits']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arms',nargs='+');p.add_argument('--jobs',type=int,default=5)
    opt=p.parse_args()
    with ThreadPoolExecutor(opt.jobs)as pool:
        tasks=[f.stem for f in sorted((L/'fit').glob('*.npz'))if '.' not in f.stem]
        assert len(tasks)==32
        list(pool.map(lambda tag:fit(tag,opt.arms),tasks))

