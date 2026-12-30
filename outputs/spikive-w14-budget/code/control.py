"""Independent rerun of the no-residual subspace in the expanded model."""
from receiver import *
def check(s):
    ref=read(C/f'refs/{s}.json')
    n=ref['train'];budget=ref['calls']['receiver']['accepted']
    x=th.tensor(load(s))[None]
    def fn(a):
        p=th.tensor(a,requires_grad=True)
        f=objective(p[None],x,n)[0]*n
        f.backward()
        return float(f.detach()),p.grad.numpy()
    p,g=init('v0.0')
    fit=solve(fn,p,jac=True,bounds=bounds('v0.0'),method='L-BFGS-B',options=dict(maxiter=budget,gtol=1e-7,ftol=1e-11))
    assert np.max(abs(fit.x[5:]))==0
    error=float(np.max(np.abs(fit.x[:5]-ref['calls']['receiver']['x'])))
    # Diagnostic only. The production run preserves the original solver settings.
    fixed=solve(fn,p,jac=True,bounds=bounds('v0.0'),method='L-BFGS-B',options=dict(maxiter=budget,gtol=0.,ftol=0.))
    delta=float(np.max(np.abs(fixed.x[:5]-ref['calls']['receiver']['x'])))
    return dict(scene=s,steps=int(fit.nit),goal=budget,maxAbs=error,estimates=fit.x[:5].tolist(),
                reason=str(fit.message),strictSteps=int(fixed.nit),strictError=delta,strictReason=str(fixed.message))
if __name__=='__main__':
    th.set_num_threads(1)
    with ProcessPoolExecutor(4) as pool:results=list(pool.map(check,keys()))
    print(len(results),'max',max(r['maxAbs'] for r in results),sum(r['steps']==r['goal'] for r in results))
    write(C/'checks/control.json',results)
