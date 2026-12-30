"""Fit an event-conditioned logistic neuron with jointly regularized W and B.

The units are natural log odds at temperature 1. Zero input anchors the
old continuous baseline. This does not assert that the resting voltage is
directly observed. Branches share no teacher or evaluation data.
"""
from sweep import *
from scipy.special import expit
from scipy.optimize import minimize

def design(x):
    a,g,z,noise,cs,u,v,db,p=x[:,4:13].T
    currents=x[:,13:19]
    xw=currents/(1+currents.sum(1,keepdims=True))
    xb=np.stack([np.ones(len(x)),z,noise,cs,2*u-1,2*v-1,db,2*p-1,z*cs,z*(2*p-1)],1)
    return a+g*xw.sum(1),np.column_stack([xb,xw,z[:,None]*xw])

def sample(tag):
    root=F/f'record/{tag}'
    stim=json.loads((HERE/f'metrics/fits/{tag}.stim.json').read_bytes())
    obs=json.loads((HERE/f'metrics/fits/{tag}.obs.json').read_bytes())
    with np.load(root.with_suffix('.npz'))as h:
        r={k:h[k]for k in h.files}
    trace=np.fromfile(root.with_suffix('.bin'),'<f4').reshape(-1,22)
    assert sha(trace)==stim['trace'] and {k:sha(x) for k,x in r.items()}==obs['stats']
    assert stim['m']['patterns']==PATTERNS
    x=trace.astype('d')
    raw,H=design(x)
    cycle,pattern=x[:,20:22].astype(int).T
    # Comparisons well away from rounding boundaries must match the event simulator.
    test=(pattern>0)&(x[:,13:19].sum(1)>0)&(np.abs(raw)>1e-5)
    assert np.array_equal(x[test,3]>0,raw[test]>0)
    # One unit per cycle, independent of the number of repeated interventions.
    # Use a single pseudo-observation from the frozen base membrane as a
    # stabilizer. Occlusion never becomes a zero membership label.
    n=r['n'].astype('d'); y=r['y'].astype('d')
    rest=pattern==0
    reliability=n/(1+n)
    reliability[rest]=1
    target=(expit(raw)+y)*.5
    target[rest]=expit(raw[rest])
    # Alternate nuisance intercept: condition each training click on its
    # expected rate before the joint fit. This is a dev arm only.
    def centered():
        m=r['y'].astype('d').clip(1.e-4,1-1.e-4)
        log=np.log(m/(1-m))
        w=reliability*(pattern==1)
        goal=np.bincount(cycle,w*expit(raw),minlength=90)
        lo,hi=np.full(90,-25.),np.full(90,25.)
        for _ in range(26):
            mid=(hi+lo)*.5
            hirow=np.bincount(cycle,w*expit(log+mid[cycle]),minlength=90)>goal
            hi=np.where(hirow,mid,hi); lo=np.where(hirow,lo,mid)
        z=.5*(expit(raw)+expit(log+(.5*(lo+hi))[cycle]))
        z[rest]=target[rest]
        return z
    # Hold out every sixth source throughout its seven stimuli. Interleaved
    # cameras, masks and the old model are not independent, so report this
    # diagnostic only as a source hold-out.
    hold=cycle%6==5
    a=r['addr'].astype(int)
    assert a.min()>0 and a.max()<K
    return dict(raw=raw,H=H,y=target,centered=centered(),teacher=y,conf=reliability,
                addr=a,cycle=cycle,pattern=pattern,hold=hold,x=x,tag=tag)

def mapping(tie):
    A=np.eye(22)
    if tie=='full':return A
    if tie=='timeless':return np.column_stack((A[:,:10],A[:,10:13]+A[:,13:16],A[:,16:19]+A[:,19:22]))
    if tie=='sourceless':return np.column_stack((A[:,:10],*(A[:,k:k+3].sum(1)for k in range(10,22,3))))
    if tie=='flat':return np.column_stack((A[:,:10],A[:,10:16].sum(1),A[:,16:22].sum(1)))
    raise ValueError(tie)

def solve(data,quiet=False,tie='full',perturb=True,center=False,development=False,lam=1.):
    sel=(data['conf']>0)
    if not perturb:sel&=data['pattern']==1
    if development:sel&=~data['hold']
    a=data['addr'][sel];c=data['cycle'][sel];p=data['pattern'][sel]
    B=mapping(tie);x=data['H'][sel]@B
    nt=x.shape[1]
    y=data['centered' if center else 'y'][sel]
    u=data['raw'][sel]
    # Normalize repeated stimuli per source, independent of observed object size.
    w=data['conf'][sel]
    run=c*len(PATTERNS)+p
    w=w/np.bincount(run)[run]
    w=w/np.maximum(1,np.bincount(c,w)[c])
    penalty=np.r_[np.diag(B.T@B),np.ones(K)]*lam
    def objective(theta):
        v=u+x@theta[:nt]+theta[nt:][a]
        # Stable soft-label cross entropy, including an L2 prior for each
        # active coefficient. Retains the cross block of the Fisher matrix.
        loss=w@(np.logaddexp(0,v)-y*v)+.5*(theta*penalty)@theta
        grad=w*(expit(v)-y)
        return loss,penalty*theta+np.r_[x.T@grad,np.bincount(a,grad,minlength=K)]
    initial=np.zeros(nt+K)
    start=objective(initial)[0]
    sol=minimize(objective,initial,method="L-BFGS-B",jac=True,options={"ftol":1e-13,"gtol":2.e-7,"maxiter":120,"maxcor":16})
    coef=B@sol.x[:nt]
    soma=sol.x[nt:]
    assert abs(sol.jac).max()<2.e-5 and sol.fun<=start+1.e-9 and np.isfinite(sol.x).all()
    beta=dict(b=coef[:10].tolist(),w=coef[10:].tolist(),soma=soma.tolist())
    au=dict(objective=float(sol.fun),initial=float(start),grad=float(np.abs(sol.jac).max()),
            iterations=int(sol.nit),examples=int(len(a)),sources=int(len(set(c))),address_count=int((np.bincount(a)>0).sum()),
            ridge=lam,w_norm=float(np.linalg.norm(coef[10:])),b_norm=float(np.linalg.norm(coef[:10])),
            soma_norm=float(np.linalg.norm(soma)))
    if tie=='full' and perturb and not development:
        h=expit(u+x@sol.x[:nt]+soma[a]); gram=x.T@((h*(1-h)*w)[:,None]*x)
        diag=np.linalg.eigvalsh(gram)
        au.update(fisher_rank=int(np.linalg.matrix_rank(gram)),smallest=float(diag.min()),cross=float(np.linalg.norm(gram[:10,10:])))
    if development:
        h=(data['pattern']==1)&data['hold']&(data['conf']>0)
        v=data['raw'][h]; target=data['teacher'][h]; conf=data['conf'][h]
        pred=v+data['H'][h]@coef+soma[data['addr'][h]]
        dev=data['cycle'][h];conf/=np.bincount(dev,conf)[dev]
        for k,z in [('ref',v),('fit',pred)]:
            au[k+'_nll']=float(np.average(np.logaddexp(0,z)-target*z,weights=conf))
            au[k+'_mse']=float(np.average((target-expit(z))**2,weights=conf))
    return beta,au

def fit(st,more=False):
    sc,t=st;tag=job(sc,t);tic=time.monotonic()
    data=sample(tag)
    save=HERE/f'models/{tag}.json'
    if more:bank=json.loads(save.read_bytes())
    else:bank={}
    params=bank.setdefault('params',{}); stats=bank.setdefault('stats',{})
    if not more:
        configs={'wbAll':{},'wbCentered':dict(center=True),'wbDev':dict(development=True)}
    else:
        configs={'wbTime':dict(tie='timeless'),'wbSource':dict(tie='sourceless'),'wbNominal':dict(perturb=False)}
    for key,cfg in configs.items():
        params[key],stats[key]=solve(data,**cfg)
    stim=HERE/f'metrics/fits/{tag}.stim.json'
    ob=HERE/f'metrics/fits/{tag}.obs.json'
    bank.update(scene=sc,teacher=t,stimuli=sha(stim.read_bytes()),response=sha(ob.read_bytes()))
    save.with_suffix('.part').write_text(json.dumps(bank,separators=(',',':'),allow_nan=False))
    save.with_suffix('.part').replace(save)
    print(tag,round(time.monotonic()-tic,2),*[round(stats[k]['objective']-stats[k]['initial'],3) for k in configs],flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(6)as pool:
        list(pool.map(lambda st:fit(st,'--ablate' in sys.argv),[(s,t)for s in SCENES for t in FIELDS]))

