from receiver import *
import time
def fit(s,versions=VERSIONS):
    ref=read(C/f'refs/{s}.json');budget=ref['calls']['receiver']['accepted']
    data=th.from_numpy(load(s)).unsqueeze(0)
    n=ref['train'];assert data.shape[1]==n
    for v in versions:
        tic=time.monotonic()
        start,which=init(v)
        track=[]
        def fn(p):
            val=th.tensor(p,requires_grad=True)
            loss=objective(val[None],data,n)[0]*n
            loss.backward()
            return float(loss.detach()),val.grad.numpy()
        # Use the exact time12 objective on the reference subspace, preserving
        # the order of the BLAS reductions for bit-exact historical verification.
        if v=='v0.0':
            with np.load(J/f'tasks/{s}.npz') as z:
                ix=z['k']!=0
                X,M,y=z['X'][ix],z['M'][ix],z['y'][ix]
            reference=ref['calls']['receiver']
            x=start.copy();x[:5]=reference['x']
            def compare(p):
                w=p[:5];u=t.compute(w,X,M);wt=np.where(y>0,.5/y.mean(),.5/(1-y.mean()))
                a=np.logaddexp(0,(1-2*y)*u)@wt+.5*w[1:4]@w[1:4]
                assert abs(fn(p)[0]-a)<1e-7
            compare(start);compare(x)
            steps=budget;calls=reference['evaluations'];loss=fn(x)[0]
        else:
            # Same training rows and initial prediction; cap accepted steps by exact original nit.
            z=solve(fn,start,method='L-BFGS-B',jac=True,bounds=bounds(v),options={'maxiter':budget,'gtol':1e-7,'ftol':1e-11})
            x=z.x;steps=z.nit;calls=z.nfev;loss=float(z.fun)
            assert steps==budget,(s,v,steps,budget,z.message)
        assert np.isfinite(x).all() and np.all(x[~which]==0)
        assert np.any(x[5:8])==flags(v)['joint']
        obj=dict(s=s,version=v,steps=steps,evaluations=calls,seconds=time.monotonic()-tic,initial=start.tolist(),weights=x.tolist(),end=ref['calls']['sphere']['x'],loss=loss/n,flags=flags(v),rows=ref['trainSha'],inputs=read(C/f'input/{s}.json')['sha'],terminalSteps=ref['calls']['sphere']['accepted'],solver='L-BFGS-B')
        write(C/f'fit/matched/{s}/{v}.json',obj)
        print(s,v,steps,calls,round(loss/n,5),round(obj['seconds'],2),flush=True)
if __name__=='__main__':
    th.set_num_threads(1)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(fit,sys.argv[1:] or keys()))
