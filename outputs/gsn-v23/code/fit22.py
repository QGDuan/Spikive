"""Fit an address relay, signed feedback, and conditional receiver bias jointly.
The only observations are frozen responses of this field on training cameras.
The provisional trajectory is exogenous. No blind seeds or masks are loaded."""
from state22 import *
from fit21 import calibrated
from scipy.special import expit,logit
from scipy.optimize import minimize
import torch
PREV=J.parent/'gsn-v21'
# address input x (21 original + log-radius + basis + 3 rejection statistics)
# soma h (5 original + two radial deviations + 6 local terms)
AX='reject_fraction reject_forward reject_reverse'.split()
HX='local_reject active terminal contrast core_x_near spatial_disagreement'.split()
FX='excite_delta inhibit_delta'.split()
# Negative currents have nonpositive coefficients. Zero is a possible fit.
NEG=['reject_fraction','reject_forward','reject_reverse','local_reject','spatial_disagreement','inhibit_delta']
POS=['excite_delta']
def augment(tag,pack):
    old=meta(J/f'metrics/fits/{tag}.observations.json')
    with np.load(X/f'compact/spread/{tag}.npz')as a:
        c=a['codes'];p=a['gain'].reshape(K,K).astype('d')/255.
    mass=np.bincount(c,minlength=K).astype('d'); mass[0]=0
    state=meta(J/f'metrics/fits/{tag}.state.json')
    n=len(c);m=len(pack['seeds'])
    with np.load(L/f'record/{tag}.npz')as a:
        reject=np.unpackbits(a['contact'],axis=1,count=n)
        reject.flat[a['idx']]=0
    count=np.stack([np.bincount(c[row!=0],minlength=K) for row in reject]).astype('d')
    assert not count[:,0].any()
    assert (count.sum(1)==[r['stop']+r['wait']for r in state['records']]).all()
    adj=np.memmap(R/f"stage/{tag.split('_')[0]}.adj",'<u4',mode='r',shape=(n,12))
    j=pack['rows'];g=pack['code'];loc=reject[np.arange(m)[:,None,None],adj[j]].mean(2)
    rad=meta(J/f'metrics/fits/{tag}.radial.json')
    with np.load(L/f'fit/{tag}.radial.npz')as data:
        rx,rh=data['x'],data['h']
        assert sha(rx)==rad['x'] and sha(rh)==rad['h']
    x=pack['x'];h=pack['h'];out=pack['out'];active=out>0
    den=(p@mass).clip(1)
    veto=np.stack([count/mass.clip(1),(count@p)/count.sum(1,keepdims=True).clip(1),
                   (count@p.T)/den],-1)
    # Evidence for an ambiguous object rim, measured against its own address.
    ext=np.stack([loc,active,out==65535,h[:,:,0]*h[:,:,1],active*h[:,:,1],
                  np.maximum(0,-rh[:,:,1])],-1)
    np.fill_diagonal(p,0.) # a relay cannot count its own output as corroboration
    return (np.concatenate((x,rx,veto),-1),np.concatenate((h,rh,ext),-1),
            old['x']+['log_radius','support_radius']+AX,old['h']+['delta_log_radius','delta_support_radius']+HX,
            p,mass)
def fitone(pack,aug,mode):
    x,h,ax,hx,p,mass=aug
    labels=ax+hx+FX
    nx=x.shape[-1];nh=h.shape[-1]
    assert (nx,nh)==(26,13)
    # Common loss, common regularizer. Exclude the auxiliary camera moments.
    drop=['camera','symmetric','echo']
    if 'Independent' in mode:drop+=['active','terminal','core_x_near','first_wave']
    if 'Tied' in mode:drop+=['direct','delayed','early_fraction','first_wave']
    bounds=[(0,0) if k in drop else (None,0) if k in NEG else (0,None) if k in POS else (None,None)for k in labels]
    code=pack['code'];conf=pack['conf'].astype('d');active=pack['out']>0
    w=pack['wt']*conf/(1+conf)
    w/=w.sum(1,keepdims=True).clip(1e-12)
    raw=pack['y'].astype('d')
    q=calibrated(raw,w*1e5,active,'Harmonic' if 'Harm' in mode else 'Geometric')
    # Agreement is an explicit model assumption, not a claim that cameras are iid.
    # Two draws: if they disagree, preserve the provisional state.
    target=q*q+2*q*(1-q)*active if 'Pair' in mode else q
    m,k=w.shape
    i=code[None,:]+np.arange(m)[:,None]*K
    def aggregate(v):return np.bincount(i.ravel(),weights=v.ravel(),minlength=m*K).reshape(m,K)
    wm=aggregate(w);qm=aggregate(w*q)/wm.clip(1e-14)
    # No thinning of the soma observations. Balance the two levels in the same loss.
    size=int((wm>0).sum())*2
    device='cuda'
    def D(a):return torch.as_tensor(a,dtype=torch.double,device=device)
    X0,H0,M,Pa,Q,V,Y,A,W,WM=map(D,(x,h,mass,p,q,qm,target,x[:,:,16]*mass,w*.5/w.sum(),wm*.5/w.sum()))
    col=torch.as_tensor(code,dtype=torch.long,device=device)
    def design(beta):
        v=X0@beta[:nx]
        # Signed change in active population requested by the learned relay.
        # Outgoing evidence cannot be self-reinforced on the address diagonal.
        r=torch.sigmoid(v)
        plus=torch.relu(2*r-1)*(M-A).clamp_min(0)
        minus=torch.relu(1-2*r)*A
        def send(a):
            return (a/(1+a.sum(1,keepdim=True)))@Pa
        pos=send(plus);neg=send(minus)
        z=v+beta[-2]*pos+beta[-1]*neg
        current=z[:,col]+H0@beta[nx:nx+nh]
        return v,current,z,pos,neg
    def func(b):
        beta=D(b).requires_grad_(True)
        v,z,*_=design(beta)
        def nll(z,y,w):return (torch.nn.functional.binary_cross_entropy_with_logits(z,y,reduction='none')*w).sum()
        obj=(nll(v,V,WM)+nll(z,Y,W))*size+.5*(beta[1:]**2).sum()+.5e-5*beta[0]**2
        obj.backward()
        val=float(obj.item())
        return val,beta.grad.cpu().numpy()
    start=np.zeros(len(labels))
    start[0]=logit(np.clip((q*w).sum()/w.sum(),1e-6,1-1e-6))
    initial=func(start)[0]
    # Small parameter space. Full BFGS memory on the active coordinates.
    opt=minimize(func,start,jac=True,bounds=bounds,method='L-BFGS-B',
                 options=dict(maxiter=155,maxcor=45,ftol=1.e-10,gtol=1.e-4,maxls=35))
    b=opt.x;init=initial/size;end=opt.fun/size
    assert init>end and np.isfinite(b).all()
    v,j,z,ep,en=[a.cpu().numpy()for a in design(D(b))]
    # F2 break-even on the address evidence. This is an addressing threshold,
    # distinct from the sign of the decision at the receiving membrane.
    prob=expit(z);a=0.
    for _ in range(40):
        on=prob>a
        th=(prob[on]*wm[on]).sum()/(4*(wm*qm).sum()+wm[on].sum()+1e-15)
        if abs(a-th)<1e-10:break
        a=th
    cut=float(logit(np.clip(th,1.e-6,.5)))
    cand=(z[:,code]>=cut)|active
    emit=(j>=0)&cand
    def fraction(x):return float((w*x).sum()/w.sum())
    grad=opt.jac.copy()
    for k,(lo,hi) in enumerate(bounds):
        if (b[k]==lo and grad[k]>0)or (b[k]==hi and grad[k]<0):grad[k]=0
    return dict(params=b.tolist(),columns=labels,release=cut,init=init,final=end,size=size,
             residual=float(np.linalg.norm(grad)/size),status=int(opt.status),iterations=int(opt.nit),
             positive=float(ep.max()),negative=float(en.max()),qmass=fraction(q),before=fraction(active),
             after=fraction(emit),relay=fraction(emit&~active),revoke=fraction(~emit&active),
             supported=int((w>0).sum()),available=int(w.size),target=sha(target),weights=sha(w))
def solve(tag,modes):
    tic=time.time()
    path=J/f'models/{tag}.json'
    obs=meta(J/f'metrics/fits/{tag}.observations.json')
    old=meta(PREV/f'metrics/fits/{tag}.observations.json')
    assert obs==old,tag
    with np.load(L/f'fit/{tag}.npz')as f:pack={k:f[k] for k in f.files}
    assert all(sha(v)==obs['digest'][k] for k,v in pack.items())
    model=dict(scene=obs['scene'],teacher=obs['teacher'],support_sha=obs['support_sha'],
               feature=meta(J/f'metrics/fits/{tag}.state.json')['feature'],fits={})
    if path.exists():
        prev=meta(path)
        assert all(prev[k]==model[k] for k in model if k!='fits')
        model['fits']=prev['fits']
    if all(k in model['fits']for k in modes):return
    aug=augment(tag,pack)
    for arm in modes:
        if arm in model['fits']:continue
        d=fitone(pack,aug,arm)
        model['fits'][arm]=d
        path.with_suffix('.tmp').write_text(json.dumps(model,indent=1))
        path.with_suffix('.tmp').replace(path)
        print(tag,arm,'s',round(time.time()-tic,2),'steps',d['iterations'],d['status'],'res',round(d['residual'],8),
              'loss',round(d['final'],5),'relay/revoke',round(d['relay'],4),round(d['revoke'],4),
              'feedback',np.round(d['params'][-2:],3),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('modes',nargs='+');parser.add_argument('--tag')
    args=parser.parse_args()
    torch.set_num_threads(1)
    for t in FIELDS:
        for s in SCENES:
            tag=job(s,t)
            if args.tag and tag!=args.tag:continue
            while not (L/f'fit/{tag}.radial.npz').exists():time.sleep(1)
            solve(tag,args.modes)

