"""V16. Backprojected RGB evidence, moment-preserving local splits and two-fold shrinkage.
Fit has no access to evaluation cameras. Four starting points never share fitted values.
"""
from train15 import *
from utils.training import _ssim
Z=Path(__file__).resolve().parent
BASE=OUT/'gsn-v15'
COST=240
METHOD='moments-rgb16-1'
# Axial separation / common new sigma, weak component fraction of summed peaks.
SEP=.50
FRACTION=.16
BUDGET=12
def init():
    driver=setup_device();torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(13200*2**20/torch.cuda.get_device_properties(0).total_memory)
    return driver
def training_data(d):
    train=d.train
    assert not set(train)&set(d.held)
    # Restrict the accessible keys. Fit may only index train images.
    return SimpleNamespace(cam={v:d.cam[v]for v in train},gt={v:d.gt[v]for v in train},
                           folds=(train[::2],train[1::2]),train=train,radius=d.radius,
                           pipe=d.pipe,bg=d.bg,window=d.window)
def rgb(d,m,v,c=None):return render(d.cam[v],m,d.pipe,d.bg,override_color=c)['render']
def adjoint(d,m,v,coeff):
    c=torch.ones_like(m._xyz,requires_grad=True)
    return torch.autograd.grad(rgb(d,m,v,c),c,grad_outputs=coeff.contiguous())[0]
def select(m,d):
    n=len(m._xyz);cov=torch.zeros((2,n,3),device='cuda')
    p=m._xyz;p.requires_grad_(True)
    with torch.no_grad():basis=build_rotation(m._rotation)[:,:,:2].contiguous()*m.get_scaling[:,None,:]
    ax=torch.zeros_like(m._scaling)
    for j,views in enumerate(d.folds):
        for v in views:
            y=rgb(d,m,v);e=y-d.gt[v];r=e.detach().square().sum(0)
            g=torch.autograd.grad((e.square()+(4./255)**2).sqrt().mean(),p)[0]
            ax.add_((g[:,:,None]*basis).sum(1).abs())
            # Exact color adjoint, including depth order and occlusion.
            w=adjoint(d,m,v,torch.stack([r,torch.ones_like(r),torch.zeros_like(r)]))
            cov[j,:,0:2]+=w[:,:2];cov[j,:,2]+=w[:,1].square()
            del y,e,r,g,w
    p.requires_grad_(False)
    energy,mass,m2=cov.unbind(2)
    neff=mass.square()/m2.clamp_min(1.e-20)
    # Reject single-view hot spots, favor projected residuals visible in both halves.
    support=(energy.prod(0).clamp_min(0)).sqrt()*neff.amin(0)/(1.+neff.amin(0))
    a=m.get_opacity[:,0]
    # For low alpha the leading error of replacing additive density by alpha-composited
    # children is quadratic. Prefer a multi-view residual per squared opacity.
    score=support/(a.square()+(1./32)**2)
    ok=(support>0)&(a*FRACTION>=2./255)&(a<.5)
    num=n//BUDGET
    assert int(ok.sum())>=num,(int(ok.sum()),num)
    ids=score.masked_fill(~ok,-1).topk(num).indices
    axis=ax[ids].argmax(1)
    return ids,axis,dict(eligible=int(ok.sum()),median_effective_views_per_half=float(neff[:,ids].amin(0).median()),
                         median_weight_sum=float(mass[:,ids].sum(0).median()),mean_parent_alpha=float(a[ids].mean()),
                         selected_percents=[float(q)for q in torch.quantile(a[ids],torch.tensor([.1,.5,.9],device='cuda'))])
def moments(a):
    # Closed-form raw moments of T=G1+G2-G1*G2 in a parent surfel's local chart.
    # q=overlap mass / sum of the two unattenuated masses.
    r=SEP;f=FRACTION
    def local(b):
        q=b*f*(1-f)*.5*math.exp(-r*r/4)
        mu=(f-q*.5)*r/(1-q)
        kx=((1+f*r*r-q*(.5+r*r/4))/(1-q)-mu.square()).rsqrt()
        ky=((1-q*.5)/(1-q)).rsqrt()
        return mu,kx,ky,1-q
    b=a.clone()
    for _ in range(8):
        mu,kx,ky,z=local(b)
        b=a/(kx*ky*z)
    mu,kx,ky,z=local(b)
    return b*(1-f),b*f,-mu*kx,(r-mu)*kx,kx,ky,(b*kx*ky*z-a).abs()
@torch.no_grad()
def split(m,ids,axis):
    n=len(m._xyz);j=torch.arange(n,n+len(ids),device='cuda')
    ix=torch.cat([torch.arange(n,device='cuda'),ids])
    a=m.get_opacity[ids,0];left,right,dx,dy,k,l,err=moments(a)
    assert (left<1).all() and (right<1).all() and float(err.max())<1.e-6
    frame=build_rotation(m._rotation[ids]);size=m.get_scaling[ids,axis]
    tangent=frame[torch.arange(len(ids),device='cuda'),:,axis]*size[:,None]
    for key in PARAMS:
        setattr(m,key,torch.nn.Parameter(getattr(m,key)[ix].contiguous(),requires_grad=False))
    m._semantic=m._semantic[ix].contiguous()
    m._xyz[ids]+=dx[:,None]*tangent;m._xyz[j]+=dy[:,None]*tangent
    for pair,b in ((ids,left),(j,right)):
        m._scaling[pair,axis]+=k.log();m._scaling[pair,1-axis]+=l.log()
        m._opacity[pair,0]=torch.logit(b)
    return ix,dict(n_in=n,n_out=len(ix),splits=len(ids),axis0=int((axis==0).sum()),max_mass_error=float(err.max()),
                   median_child_shift=float((size*dy).median()),median_parent_shift=float((-size*dx).median()),
                   median_child_alpha=float(right.median()),min_child_alpha=float(right.min()))
def snapshot(m):return [p.detach().clone()for p in get_params(m)[:5]]
@torch.no_grad()
def apply(m,a):
    for p,q in zip(get_params(m)[:5],a):p.copy_(q);p.requires_grad_(False);p.grad=None
def optimize(m,d,fold,log):
    fit=d.folds[fold];order=order_of(fit,COST,2640)
    assert set(order)==set(fit) and not set(order)&set(d.folds[1-fold])
    params=get_params(m)[:5]
    for p in params:p.requires_grad_(True)
    rates=[1.6e-6*d.radius,5.e-4,1.e-4,.000625,.0025]
    opt=torch.optim.Adam([dict(params=[p],lr=r)for p,r in zip(params,rates)],eps=1.e-10,fused=True)
    start=time.monotonic()
    for i,v in enumerate(order):
        ratio=.1+.9*math.cos(.5*math.pi*i/COST)**2
        for group,r in zip(opt.param_groups,rates):group['lr']=r*ratio
        opt.zero_grad(set_to_none=True)
        y=rgb(d,m,v);e=y-d.gt[v]
        # Smooth L1, a small photometric L2 term, and a local structural term.
        loss=.65*(e.square()+(4./255)**2).sqrt().mean()+.15*e.square().mean()/(16./255)+.2*(1-_ssim(y,d.gt[v],d.window,11,3))
        loss.backward();opt.step()
        if i in (0,COST-1) or (i+1)%80==0:
            entry=dict(fold=fold,step=i+1,view=v,loss=float(loss.detach()),seconds=time.monotonic()-start,
                       peak_mib=torch.cuda.max_memory_allocated()/2**20)
            log.append(entry);assert math.isfinite(entry['loss'])
        del y,e,loss
    opt.zero_grad(set_to_none=True)
    for p in params:p.requires_grad_(False)
    return sha(np.array(order,'<i4'))
def fit(m,d):
    base=snapshot(m);proposals=[];trace=[];folds=[]
    stats=torch.zeros_like(m._xyz)
    for j in range(2):
        check=d.folds[1-j]
        stamp=optimize(m,d,j,trace)
        proposals.append(snapshot(m))
        with torch.no_grad():test={v:rgb(d,m,v).clamp(0,1)for v in check}
        apply(m,base)
        totals=torch.zeros(3,device='cuda')
        for v in check:
            with torch.no_grad():
                y=rgb(d,m,v).clamp(0,1);dy=test.pop(v)-y;r=d.gt[v]-y
                coeff=torch.stack([(r*dy).sum(0),dy.square().sum(0),r.square().sum(0)])
                totals+=coeff.mean((1,2))
            stats+=adjoint(d,m,v,coeff)
        folds.append(dict(fit=d.folds[j],check=check,order_sha=stamp,projected_moments=totals.tolist()))
    # Consistency of independent predictions on the other half.
    a,b,c=stats.unbind(1);regularizer=b.mean().clamp_min(1.e-20)
    global_mix=(a.mean()/regularizer).clamp(0,1)
    blend=((a+regularizer*global_mix)/(b+regularizer)).clamp(0,1)
    raw=[(x+y)*.5 for x,y in zip(*proposals)]
    safe=[old+blend.view(-1,*(1,)*(old.ndim-1))*(new-old)for old,new in zip(base,raw)]
    info=dict(mean=float(blend.mean()),full=float((blend==1).float().mean()),zero=float((blend==0).float().mean()),
              global_mix=float(global_mix),blend_sha=sha(blend.cpu().numpy()),folds=folds)
    return base,raw,safe,info,trace
def run(sc,t,d):
    start=time.monotonic();tag=job(sc,t);src=V/f'ply/{sc}/{t}.ply'
    h,x=ply(src);ref=meta(src);assert sha(src.read_bytes())==ref['ply_sha']
    n=len(x);rows=[];torch.cuda.reset_peak_memory_stats()
    m=from_ply(src,3)
    assert not m._semantic.requires_grad
    fitd=training_data(d)
    ids,axis,rec=select(m,fitd)
    ix,rec2=split(m,ids,axis);rec.update(rec2)
    print(tag,'split',rec,flush=True)
    base,raw,safe,info,trace=fit(m,fitd)
    apply(m,safe)
    index=ix.cpu().numpy().astype('<i4')
    y=matrix(x[index],m)
    assert np.array_equal(x[index,61:],y[:,61:]) and np.array_equal(x[index,9:54],y[:,9:54])
    assert not m._semantic.requires_grad and m._semantic.grad is None
    assert np.array_equal(index[:n],np.arange(n)) and len(np.unique(index[n:]))==len(index)-n
    rec['axis_sha']=sha(axis.cpu().numpy().astype('u1'))
    rec['median_after_child_alpha']=float(m.get_opacity[n:,0].median())
    np.save(Z/f'metrics/{tag}_axis.npy',axis.cpu().numpy().astype('u1'),allow_pickle=False)
    record=save(R.parent/'ply',sc,t,h,y,index,dict(source=ref['ply_sha'],steps=COST*2,arm='U16',method=METHOD,initial=n))
    del y
    print(tag,'published',record['n'],'blend',info['mean'],'seconds',round(time.monotonic()-start,2))
    # The PLY is already sealed before any held-out rendering is computed.
    measure(m,d,sc,t,'U16',COST*2,rows)
    apply(m,raw);measure(m,d,sc,t,'Raw16',COST*2,rows)
    apply(m,base);measure(m,d,sc,t,'Split16',0,rows)
    dump(Z/f'metrics/{tag}_rgb.csv',rows)
    dump(Z/f'metrics/{tag}_progress.csv',trace)
    report=dict(scene=sc,teacher=t,seconds=time.monotonic()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        method=METHOD,train=d.train,held=d.held,teacher_views=d.teachers,rate_radius=d.radius,steps=COST*2,
        source=ref,result=record,splits=[rec],validation=info)
    dst=Z/f'metrics/{tag}_train.json';dst.with_suffix('.writing').write_text(json.dumps(report,indent=1));dst.with_suffix('.writing').replace(dst)
    print('DONE',tag,round(report['seconds'],3),flush=True)
if __name__=='__main__':
    driver=init()
    for sc in sys.argv[1:] or SCENES:
        todo=[t for t in FIELDS if not ((Z/f'metrics/{job(sc,t)}_train.json').exists()and (R.parent/f'ply/{sc}/{t}.json').exists())]
        if not todo:continue
        d=prepare(sc)
        for t in todo:
            run(sc,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
