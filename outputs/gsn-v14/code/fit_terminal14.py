"""Fit a separate end-of-frontier readout. Predict whether a held-out centre
belongs to the sender, with no occupancy label for that centre as an input.
The teacher is the sign of a full-dimensional two-prototype competition
within *this PLY*. Every model gets a fresh training and validation split."""
import time12
from time12 import *
from scipy.special import logit
target=ROOT/'models/end14'
def train14(job):
    sc,t=job
    ref=json.loads((DEST/(sc+'_'+t+'.json')).read_text())
    info=json.loads((PLY/sc/(t+'.json')).read_text())
    n=info['n'];cloud=np.memmap(PLY/sc/(t+'.ply'),dtype='<f4',mode='r',offset=info['header'],shape=(n,110))
    x=cloud[:,:3].copy();f=cloud[:,61:93].copy()
    adj=np.fromfile(ADJ/(sc+'.adj'),'<u4').reshape(n,12)
    assert digest(f)==ref['feature_sha']==info['feature_sha'] and digest(adj)==ref['adj_sha']
    f=unit(f);rng=np.random.default_rng(124021)
    valid=np.flatnonzero(dot(f,f)>.5)
    # Spatially competing sources, across 7 geometric densities.
    q=rng.choice(valid,min(65536,len(valid)),replace=False);a,b=pairs(x,q,valid,rng)
    j=adj[q];F=f[q];A=f[a];B=f[b];U=f[j]
    y=dot(F,A-B)>0
    nbr=dot(U,(A-B)[:,None])>0
    strength=.5*(1+dot(U,F[:,None]))
    support=(1+(strength*nbr).sum(1))/(2+strength.sum(1))
    # A compressed source vote from random orthogonal feature projections.
    scores=[]
    for _ in range(8):
        P=np.linalg.qr(rng.normal(size=(32,8)))[0].astype('f4')
        scores.append(dot(unit(F@P),unit(A@P)-unit(B@P)))
    responses=np.stack(scores,1)
    votes=(responses>0).mean(1)
    reliable=np.abs(dot(F,A-B))>0
    fit=(rng.permutation(len(q))%5!=0)&reliable
    val=(~fit)&reliable
    output={'scene':sc,'teacher':t,'feature':ref['feature_sha'],'adj':ref['adj_sha'],'train':digest(q[fit]),'test':digest(q[val]),'valid':int(val.sum())}
    rec=dict(teacher=t,scene=sc,n_fit=int(fit.sum()),n_test=int(val.sum()))
    for name,p in [('sphere',votes),('signal',expit(responses/np.maximum(np.median(np.abs(responses)),1.e-6)).mean(1))]:
        X=np.column_stack((np.ones(len(q)),2*p-1,logit(support),dot(F,A)))
        def solve(mask):
            u=X[fit].copy();u[:,~mask]=0
            def obj(v):
                s=u@v;return np.logaddexp(0,(1-2*y[fit].astype(float))*s).sum()+.5*v@v,u.T@(expit(s)-y[fit])+v
            z=minimize(obj,np.zeros(4),method='L-BFGS-B',jac=True,bounds=[(None,None)]+[(0,None)]*3)
            assert z.success
            logits=X[val]@z.x
            return z.x.tolist(),np.logaddexp(0,(1-2*y[val].astype(float))*logits).mean()
        output[name],rec[name]=solve(np.array([1,1,1,1],bool))
        _,rec[name+'_single']=solve(np.array([1,1,0,1],bool))
    output['body'],rec['body']=solve(np.array([1,0,1,1],bool))
    target.mkdir(exist_ok=True)
    (target/f'{sc}_{t}.json').write_text(json.dumps(output,indent=1))
    return rec
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:rows=list(pool.map(train14,[(s,t)for s in SCENES for t in TEACHERS]))
    with (ROOT/'metrics/end14.csv').open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print({k:round(np.mean([r[k]for r in rows]),5) for k in list(rows[0])[4:]})
