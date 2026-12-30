"""Joint W, B, relay and member likelihoods on frozen native observations."""
from stimulus import *
from scipy.optimize import minimize
import argparse
import torch.nn.functional as F
# No free intercept in B for the exposure model. Its zero defines reference gain.
NAMES=['w','rho','emitter','scale','gR','simR','costR','gM','simM','costM','bR','bM','futureSim','futureCost','shuntR','shuntM','seedR','seedM','rhoM']
def reference(basis,p):
    z,v=basis
    return ((z*p).masked_fill(v<0,-1e90).softmax(1)*v.clamp_min(0)).sum(1)
def strength(u,w):
    return (u>=0)*2.*t.sigmoid(-w*u)
def score(d,v,kind):
    w,rho,k,p,gR,rR,cR,gM,rM,cM,bR,bM,fs,fc,dR,dM,sR,sM,rhoM=v.unbind()
    on=d['on'];z=d['z'];ds=d['ds'];heads=2
    W=strength(z,w)*t.zeros_like(z).masked_scatter(on,(d['angle']*strength(d['near'],w)).sum(1))
    em=2*t.sigmoid(k*(reference(d['source'],p)-d['u']))
    pulse=W*t.zeros_like(W).masked_scatter(on,em)
    leak=t.stack([rho**i for i in range(7)])[d['delay']]
    m=(pulse*leak).sum(1)
    # The same afferents drive the axon and membership traces. Their
    # retention times differ. Only the readout estimates the arrival load.
    gate=t.stack([rhoM**i for i in range(7)])[d['delay']]
    count=(on*gate).sum(1)
    read=(pulse*gate).sum(1)
    h=t.stack([m/(1.+m),read/(1.+read+(count-1)*dM)],1)
    rev=reference(d['reverse'],p)-ds
    dif=reference(d['cond'],p)-ds
    y=d['y']
    # Transmission tests the Poisson probability of at least one successful outlet.
    # The member head never reads the prospective observations.
    nxt=reference(d['future'],p).reshape(-1,2)
    local=fs*(nxt-d['peek'])-fc*d['peek']
    branches=t.logsumexp(local.masked_fill(~d['slots'],-t.inf),1)-np.log(2.)
    B=t.stack([rR*dif-cR*ds+branches+sR*rev,rM*dif-cM*ds+sM*rev],1)
    gains=t.stack([gR,gM])
    H=t.exp(B+gains)*h
    prob=-t.expm1(-H)
    loss=t.where(y>0,-t.log(prob.clamp_min(1.e-280)),H)
    # For both heads, relay-weight derivatives enter through h and through directional likelihood.
    return loss.mean(0),prob,y,F.softplus(-w*d['ring']).mean(),m
def objective(d,theta,kind,measure=False,which=None):
    v=t.tensor(theta,device='cuda',dtype=t.float64,requires_grad=not measure)
    ll,prob,y,direction,m=score(d,v,kind)
    if measure:
        return dict(n=len(y),propensity=y.mean(0).tolist(),out=prob.mean(0).tolist(),current=m.mean().item(),
            bce=ll.tolist(),accuracy=((prob>=.5)==y).double().mean(0).tolist(),active=(prob>=.5).double().mean(0).tolist(),
            disagree=float((y[:,0]!=y[:,1]).double().mean()),direction=float(direction))
    loss=(ll.sum()+direction+.5*v.square().sum()/len(y)) if which is None else ll[which]
    loss.backward()
    return float(loss.detach()),v.grad.cpu().numpy()
def solve(tr,va,kind):
    start=time.perf_counter()
    v=np.array([.06,.5,.14,2.,.75,.12,.025,.75,.12,.025,0.,0.,.12,.025,0.,.5,.02,.02,.5])
    bounds=[(0,None),(0,1),(0,None),(0,None),(None,None),(0,None),(0,None),(None,None),(0,None),(0,None),(0,0),(0,0),(0,None),(0,None)]
    bounds.extend([(0,0),(0,1),(0,None),(0,None),(0,1)])
    # The impulse to transmit sums, but the receiver deciding membership
    # learns how much of its count-dependent shunt to retain.
    v[14]=0.;bounds[14]=(0,0)
    # Precondition units of conductance and bias derivatives. Coefficients refer to the original scalar distances.
    scale=np.array([.05,1.,.1,2.,1.,.1,.05,1.,.1,.05,1.,1.,.1,.05,1.,1.,.1,.1,1.])
    def apply(x):
        f,g=objective(tr,x*scale,kind);return f,g*scale
    fit=minimize(apply,v/scale,jac=True,method='L-BFGS-B',bounds=bounds,
      options=dict(maxiter=300,ftol=1e-11,gtol=1e-8,maxls=50))
    assert fit.success and np.isfinite(fit.x).all(),fit
    par=fit.x*scale
    elapsed=time.perf_counter()-start
    probe=v.copy();probe[10:12]=-.05
    analytic=objective(tr,probe,kind)[1]
    errors=[]
    for eps in np.eye(len(probe))*1.e-6:
        numerical=(objective(tr,probe+eps,kind)[0]-objective(tr,probe-eps,kind)[0])/2e-6
        errors.append(abs(numerical-analytic@eps/1e-6))
    assert max(errors)<1.e-5,(max(errors),kind)
    gradients=[objective(tr,par,kind,which=j)[1].tolist() for j in range(2)]
    h={'arm':kind,'steps':int(fit.nit),'loss':float(fit.fun),'weights':dict(zip(NAMES,par.tolist())),
       'gain':np.exp(par[[4,7]]).tolist(),
       'finite_difference_max':max(errors),'train':objective(tr,par,kind,True),'hold':objective(va,par,kind,True),
       'receiver_scores':gradients,'time_solve':elapsed}
    return par,h
def compile_field(comp,par):
    x,g,D0,ref=comp;neighbor=strength(D0,par[0]);W=t.empty_like(neighbor)
    for ids in t.arange(len(x),device='cuda').split(16384):
        W[ids]=(zonal(x,g,ids)*neighbor[g[ids]]).sum(2)*neighbor[ids]
    return W.cpu().numpy()
def scene(s,which,root):
    t.cuda.reset_peak_memory_stats();t0=time.perf_counter()
    tr,va,comp,meta=design(s)
    prep=time.perf_counter()-t0
    for kind in which:
        tic=time.perf_counter()
        par,h=solve(tr,va,kind)
        out=root/(s+'_sam2_'+kind)
        W=compile_field(comp,par)
        assert np.isfinite(W).all()and W.max()<1.00001 and W.min()>=0
        assert not out.with_suffix('.json').exists()
        np.savez(out.with_suffix('.npz'),W=W,stimulus=comp[-1])
        save(out.with_suffix('.json'),dict(**meta,**h,W=sha(W),stimulus=sha(comp[-1]),sha=hd(out.with_suffix('.npz')),
           prep_s=prep,remaining_s=time.perf_counter()-tic,peak_MiB=t.cuda.max_memory_allocated()/2**20))
        print(s,kind,round(time.perf_counter()-tic,2),'params',np.round(par,3).tolist(),'hold',np.round(h['hold']['propensity'],3),
           np.round(h['hold']['active'],3),np.round(h['hold']['accuracy'],3),flush=True)
if __name__=='__main__':
    t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False
    parser=argparse.ArgumentParser();parser.add_argument('--scenes',nargs='+',choices=SCENES,default=SCENES)
    parser.add_argument('--methods',nargs='+',choices=['Trace'],default=['Trace'])
    parser.add_argument('--out',type=Path,default=Z/'trace/fields')
    args=parser.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    for s in args.scenes:scene(s,args.methods,args.out)
