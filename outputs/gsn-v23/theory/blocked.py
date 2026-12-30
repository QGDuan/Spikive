"""Diagnostic only. Never returns an inference model and cannot read the SAM2 protocols.
Group the 90 original training episodes by sender address; hold groups out.
Shared scene geometry, fixed upstream synapses, and the same cameras are reused.
"""
from fit23 import *
import csv,hashlib
dst=J/'theory'
def chk(tag,s,t):
    with tempfile.TemporaryDirectory(dir=L/'tmp')as tmp:
        x,ep,r,on,seed,agg,m=events(s,t,Path(tmp))
        assert sha(x)==meta(J/f'models/{tag}')['design']
        with np.load(X/f'compact/spread/{tag}.npz')as data:
            code=data['codes'][seed]
        assert (code>0).all()
        # A deterministic fold map shared across all fields.
        masks=np.array([int.from_bytes(hashlib.sha256(str(int(i)).encode()).digest()[:4],'little')%5 for i in code])
        assert len(np.unique(masks))==5
        a=agg.astype('d');obs=(r!=seed[ep])
        def arrays(k):
            vol=(a[:,k]+a[:,k+1])*obs
            p=(a[:,k]/vol.clip(1e-18)).clip(0,1)
            w=vol/np.bincount(ep,vol,minlength=90)[ep].clip(1e-18)
            return p,w
        y,wt=arrays(0);old,prior=arrays(7)
        folds=masks[ep]
        def moments(p,w,d):
            mat=np.zeros((5,d,d));rhs=np.zeros((5,d));s2=np.zeros(5)
            for k in range(5):
                idx=np.flatnonzero((folds==k)&(w>0))
                for start in range(0,len(idx),65536):
                    j=idx[start:start+65536];Xx=x[j,:d].astype('d')
                    mat[k]+=Xx.T@(Xx*w[j,None]);rhs[k]+=Xx.T@(p[j]*w[j]);s2[k]+=w[j]@w[j]
            return mat,rhs,s2
        def predict(stats,width,skip=0):
            g,b,s2=stats;pred=np.zeros_like(y);intercepts=[]
            for k in range(5):
                h=(g.sum(0)-g[k])[skip:width,skip:width]
                rhs=(b.sum(0)-b[k])[skip:width]
                sw=g[:,0,0].sum()-g[k,0,0];sq=s2.sum()-s2[k];neff=sw*sw/sq
                reg=np.eye(width-skip)*sw/neff
                if not skip:reg[0,0]=0
                beta=np.linalg.solve(h+reg,rhs)
                if not skip:intercepts.append(beta[0])
                idx=np.flatnonzero((folds==k)&(wt>0))
                for start in range(0,len(idx),65536):
                    j=idx[start:start+65536];pred[j]=x[j,skip:width].astype('d')@beta
            return np.clip(pred,0,1),intercepts
        true=moments(y,wt,40);center=moments(old,prior,26)
        result=[]
        for name,data in [('keep',(on.astype('d'),[])),('bias',predict(true,1)),('center',predict(center,26)),('cost',predict(true,26)),('no_intercept',predict(true,40,1)),('joint',predict(true,40))]:
            v,intercepts=data
            for state,idx in (('all',obs),('silent',on==0),('active',on==1)):
                w=wt*idx;w/=w.sum()
                result.append(dict(scene=s,teacher=t,addresses=len(set(code)),episodes=int(round(wt.sum())),variant=name,state=state,
                   squared_error=w@((y-v)**2),label=w@y,pred=w@v,mean_abs=w@np.abs(y-v),
                   bias_min=min(intercepts,default=0),bias_max=max(intercepts,default=0)))
        return result
def work(st):
    s,t=st;tag=job(s,t);f=dst/f'cv/{tag}.json'
    if not f.exists():f.write_text(json.dumps(chk(tag,s,t),indent=1))
    print(tag,flush=True)
    return meta(f)
if __name__=='__main__':
    (dst/'cv').mkdir(exist_ok=True)
    with ThreadPoolExecutor(3)as pool:rows=sum(pool.map(work,[(s,t)for t in FIELDS for s in SCENES]),[])
    with (dst/'blocked.csv').open('w')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for k in ('all','silent','active'):
        for v in ('keep','bias','center','cost','no_intercept','joint'):
            print(k,v,np.mean([r['squared_error']for r in rows if r['state']==k and r['variant']==v]))

