"""A prompt-conditioned spiking cell fitted to raw multi-view moments; no instance supervision."""
from design import *
from scipy.optimize import minimize
import argparse
import torch.nn.functional as F
names=['w','rho','emitter','slope','bias','similarity','prompt','receiver','length_gain','offset']+['response'+str(i)for i in range(5)]+['radius'+str(i)for i in range(5)]
def strength(d,w):return 2*t.sigmoid(-d*w)*(d>=0)
def score(d,v):
    w,rho,k,p,b,vf,vs,vj,h=v[:9].unbind()
    ls=d['xs']@v[9:]
    lj=d['xq']@v[9:]
    cs=t.sigmoid(p*(ls-d['r']))
    cj=t.sigmoid(p*(lj-d['r']))
    sh=(d['angle']*strength(d['near'],w)).sum(1)
    W=sh*strength(d['w'],w)*t.sigmoid(h*(ls[d['k']]-d['dx']))
    pulse=2*t.sigmoid(k*(.5-d['u']))*W
    memory=t.stack([rho**i for i in range(7)])[d['lag']]
    m=t.zeros_like(ls).index_add_(0,d['k'],pulse*memory)
    B=b+vf*(.5-d['z'])+vs*(cs-.5)+vj*(cj-.5)
    # Surviving odds scale with input current. No current entails zero probability.
    # rho=0 can extinguish older inputs, but every prefix includes at least one last-tick input.
    potential=t.sigmoid(B+t.log(m.clamp_min(1e-100))-t.log1p(m))
    target=1-d['y']
    voltage=(potential-d['exposure_target']).square().mean()
    length=.5*((cs-target).square()+(cj-target).square()).mean()
    rank=F.softplus(-w*d['ring']).mean()
    return t.stack([voltage,length,rank]),potential,cs,ls,m
def calc(d,par,report=False,which=None):
    v=t.tensor(par,device='cuda',dtype=t.float64,requires_grad=not report)
    losses,prob,c,l,m=score(d,v)
    if report:
        return dict(n=len(m),links=len(d['w']),risk=losses.tolist(),response=float(prob.mean()),exposure=float(m.mean()),
                    spread=float(l.std()),active=float((prob>=.5).double().mean()),held_moment=float((1-d['y']).mean()),
                    scale_corr=float(t.corrcoef(t.stack([c,1-d['y']]))[0,1]))
    loss=losses.sum()+.5*v.square().sum()/len(m) if which is None else losses[which]
    loss.backward()
    return float(loss.detach()),v.grad.cpu().numpy()
def solve(tr,va,kind):
    # The e-folding energy of a frozen-feature contrast is its decorrelated mean.
    # Linear intervention uses the unclipped first-order expansion instead.
    for d in (tr,va):
        d['exposure_target']=1.-d['y'] if kind=='Linear' else t.exp(-d['y'])
    tic=time.perf_counter()
    init=np.r_[.08,.5,1.,1.,.5,2.,1.,1.,1.,0.,np.ones(5)*.1,np.ones(5)*.2]
    scale=np.r_[.07,1.,np.ones(18)]
    bounds=[(0,None),(0,1),(0,None),(0,None),(None,None)]+[(0,None)]*4+[(None,None)]*11
    if kind=='Fixed':
        for j in range(10,20):init[j]=0;bounds[j]=(0,0)
    def energy(v):
        f,g=calc(tr,v*scale);return f,g*scale
    result=minimize(energy,init/scale,jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=350,ftol=1e-11,gtol=1e-8,maxls=50))
    assert result.success and np.isfinite(result.x).all(),result
    par=result.x*scale
    a=calc(tr,init)[1];errors=[]
    for eps in np.eye(len(init))*1.e-6:
        errors.append(abs((calc(tr,init+eps)[0]-calc(tr,init-eps)[0]-2*a@eps)/2e-6))
    assert max(errors)<1e-5,max(errors)
    report=dict(arm=kind,steps=int(result.nit),loss=float(result.fun),weights=dict(zip(names,par.tolist())),
                finite_difference_max=max(errors),initial_voltage_grad=calc(tr,init,which=0)[1].tolist(),
                train=calc(tr,par,True),hold=calc(va,par,True),solve_s=time.perf_counter()-tic)
    return par,report
def compile_field(comp,par,meta):
    x,g,i,j,mode,local,delta,phi,start=comp
    kernels=strength(local,par[0])
    W=strength(delta,par[0]);distance=t.empty_like(W)
    for r in t.arange(len(i),device='cuda').split(131072):
        W[r]*=(zonal(x,g,i[r],j[r])*kernels[i[r]]).sum(1)
        distance[r]=t.linalg.vector_norm(x[i[r]]-x[j[r]],dim=-1).clamp_min(1e-12).log()
    L=(phi.double()@cuda(par[9:])+meta['origin']).float()
    features=t.cat((x,L[:,None]),dim=1)
    active=(W>0)
    assert t.isfinite(L).all() and W.min()>=0 and W.max()<1.0001
    adjstart=np.r_[0,np.cumsum(np.bincount(i[active].cpu().numpy(),minlength=len(x)))].astype('i4')
    return dict(start=adjstart,indices=j[active].cpu().numpy(),W=W[active].cpu().numpy(),distance=distance[active].cpu().numpy(),
                mode=mode[active].cpu().numpy(),kernel=kernels.cpu().numpy(),field=features.cpu().numpy())
def scene(s,args):
    t.cuda.reset_peak_memory_stats();t0=time.perf_counter()
    tr,va,comp,meta=design(s)
    t.cuda.synchronize();prep=time.perf_counter()-t0
    for kind in args.methods:
        out=args.out/f'{s}_sam2_{kind}'
        if out.with_suffix('.json').exists():continue
        tic=time.perf_counter()
        par,stats=solve(tr,va,kind)
        fields=compile_field(comp,par,meta)
        np.savez(out.with_suffix('.npz'),**fields)
        save(out.with_suffix('.json'),dict(**meta,**stats,fields={k:sha(a)for k,a in fields.items()},sha=hd(out.with_suffix('.npz')),
            prep_s=prep,remaining_s=time.perf_counter()-tic,peak_MiB=t.cuda.max_memory_allocated()/2**20))
        print(s,kind,round(time.perf_counter()-tic,2),'params',np.round(par,3).tolist(),'hold',stats['hold'],flush=True)
if __name__=='__main__':
    t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False
    p=argparse.ArgumentParser();p.add_argument('--scenes',nargs='+',choices=SCENES,default=SCENES)
    p.add_argument('--methods',nargs='+',choices=['Scale','Fixed','Linear'],default=['Scale','Fixed','Linear'])
    p.add_argument('--out',type=Path,default=Z/'models');args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    for s in args.scenes:scene(s,args)
