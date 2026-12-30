"""Post-lock spatial competition intervention; never refits the published branch."""
from final35 import *
def lograd(e,i,j):
    r=t.linalg.vector_norm(e.x[i]-e.x[j],dim=-1)
    return r.clamp_min(1.e-9).log()
def fit_distance(e):
    d=trials(e);k=trials(e,index=True)
    q=e.q[k];a,c=e.ac[k].T
    contrast=(lograd(e,q,c)-lograd(e,q,a)).double()
    assert len(contrast)==len(d[-1])
    tr,va=[tuple(v[i].contiguous()for v in d)+(contrast[i],)for i in (d[-1]!=0,d[-1]==0)]
    y=tr[-3];wt=t.where(y>0,.5/y.mean(),.5/(1-y.mean()))
    def volt(v,D):
        return terms(v[:7],D[:-1])+v[7]*D[-1]
    def loss(x):
        v=t.tensor(x,device='cuda',dtype=t.float64,requires_grad=True)
        z=volt(v,tr)
        a,c=tr[:2];gap=(a-c)*(2*y-1)
        err=(wt*(t.nn.functional.softplus(z)-y*z)).mean()+sum(t.nn.functional.softplus(-v[i]*gap).mean() for i in [5,6])
        err=err+.5*v[[1,2,3,5,6,7]].square().sum()/len(y);err.backward()
        return float(err.detach()),cpu(v.grad)
    init=np.array([-1.,1.,1.,2.,.6,2.,2.,.1])
    bounds=[(None,None)]+[(0,None)]*3+[(.0001,.9999)]+[(0,None)]*3
    g0=loss(init)[1]
    eps=np.eye(len(init))*1e-5
    err=max(abs((loss(init+d)[0]-loss(init-d)[0])/2e-5-f)for d,f in zip(eps,g0))
    opt=minimize(loss,init,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=350,gtol=1e-8,ftol=1e-11,maxls=50))
    assert err<1e-6 and opt.success
    return dict(parameters=dict(zip(names+['beta_distance'],opt.x.tolist())),train=len(y),held=len(va[-1]),steps=int(opt.nit),loss=float(opt.fun),grad_error=float(err),start_grad=g0.tolist(),accuracy=float(((volt(gpu(opt.x),va)>=0)==va[-3].bool()).float().mean()))
def system(s):
    if s in plan:predict.D=E;return Extra(s)
    predict.D=D;return Current(s)
def train(s):
    e=system(s)
    info=fit_distance(e)
    save(L/f'metrics/spacefit/{s}.json',dict(source=e.lock,fit=info))
    print(s,info['accuracy'],info['parameters']['beta_distance'],flush=True)
def trial(s,group):
    e=system(s)
    extra=s in plan
    learn=read(L/f'metrics/spacefit/{s}.json')
    assert learn['source']==e.lock
    seeds=read(Q/'judge/nomask/seeds.json'if extra else L/'seeds.json')[s]
    par=learn['fit']['parameters']
    b,pp,f,g,rho,w,h,beta=[par[k]for k in names+['beta_distance']]
    i,mean,raw,wide,dst,weight,null,sd=response(e,learn)
    rivals=gpu(np.load(predict.D/f'graph/{s}_sam2_rivals.npy'))
    R=lograd(e,i[:,None],rivals)
    # Average log odds over three broad radii, and integrate a decorrelated physical rival separately.
    rng=np.random.default_rng(350285)
    u=gpu(rng.integers(0,e.n,size=(e.n,8),dtype=np.int32))
    global_radius=lograd(e,i[:,None],u).mean(1)
    near=R[:,2:].mean(1)
    outputs={};events=[]
    for q,seed in enumerate(seeds):
        a,ms=prompt(e,i,seed)
        c=(wide[seed]+null+sd)*.5
        logd=lograd(e,i,seed)
        amp=cpu(t.sigmoid(a*h))
        # Same geometry reference as the feature competition: half broad and half shuffled.
        prior=.5*(near[seed]+global_radius[seed])
        cond={'Space':prior-logd,'FrozenDistance':0.,'LocalRivals':near[seed]-logd,
              'FarRivals':global_radius[seed]-logd,'ReciprocalRadii':.5*(prior+.5*(near+global_radius))-logd}
        for name,z in cond.items():
            B=b+pp*(a-c)+f*a+beta*z
            B[e.f==0]=-1000
            pred,st=replay(seed,dst,16,weight,cpu(B),amp,g,rho)
            outputs.setdefault(name,[]).append(np.packbits(pred))
            events.append(dict(scene=s,q=q,seed=seed,method=name,size=int(pred.sum()),**st))
    d=L/group;d.mkdir(exist_ok=True)
    np.savez_compressed(d/f'{s}.npz',**{k:np.stack(v)for k,v in outputs.items()})
    save(L/f'metrics/spaceEvents/{s}.json',events)
if __name__=='__main__':
    t.cuda.set_per_process_memory_fraction(.29)
    batch=SCENES if sys.argv[2]=='spatial'else list(plan)
    for s in batch:
        if sys.argv[1]=='train':train(s)
        else:
            with t.inference_mode():trial(s,sys.argv[2])
        t.cuda.empty_cache()
