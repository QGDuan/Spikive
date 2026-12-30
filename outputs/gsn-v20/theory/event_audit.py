"""Independent reconstruction of the objective, and local stimulus interventions."""
from pathlib import Path
import json,hashlib,sys,csv
import numpy as np
from scipy.special import expit,logit
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
S=ROOT.parent
F=Path('/dev/shm/gsn20/record')
def read(p):return json.loads(p.read_bytes())
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def save(filename,rows):
    with (ROOT/filename).open('w',newline='',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def aggregate(x,z,addr,b,W,age,m):
    z=z[:,None]
    B=np.r_[b['b']]
    # Cross-check the signed-intercept expression in pulse20, not the trainer.
    rest=x[:,4]+B[0]+B[1]*z[:,0]+B[2]*x[:,7]+(B[3]+B[8]*z[:,0])*x[:,8]
    rest+=B[4]*(2*x[:,9]-1)+B[5]*(2*x[:,10]-1)+B[6]*x[:,11]
    rest+=(B[7]+B[9]*z[:,0])*(2*x[:,12]-1)+np.array(b['soma'])[addr]
    gains=x[:,5:6]+W[:6]+z*W[6:]
    lo=rest+np.sum(gains*m,axis=1)/(1+m.sum(1))
    one=rest+np.sum(gains[:,:3]*m[:,:3],axis=1)/(1+m[:,:3].sum(1))
    top=rest+gains.max(1).clip(0)
    active=(lo>=0)&(m.sum(1)>0)
    return dict(a=rest,voltage=lo,ceiling=top,same=active&(one>=0)&(m[:,:3].sum(1)>0),
                cross=active&((one<0)|(m[:,:3].sum(1)<=0)),fire=active,stop=(rest<0)&(top<=0))
def compute(key):
    params=read(S/f'models/{key}.json')
    stim=read(S/f'metrics/fits/{key}.stim.json');obs=read(S/f'metrics/fits/{key}.obs.json')
    x=np.fromfile(F/f'{key}.bin','<f4').reshape(-1,22)
    assert digest(x)==stim['trace']
    with np.load(F/f'{key}.npz')as sample:
        assert all(digest(sample[k])==v for k,v in obs['stats'].items())
        addr=sample['addr'].astype(int);n=sample['n'].astype('d');y=sample['y'].astype('d')
    x=x.astype(float)
    v=x[:,20].astype(int); pattern=x[:,21].astype(int); rest=pattern==0
    assert len(np.unique(v))==90 and len(stim['records'])==630
    m=x[:,13:19]; z=x[:,6]
    H=np.column_stack((np.ones(len(x)),z,x[:,7:9],2*x[:,9:11]-1,x[:,11],2*x[:,12]-1,
                       x[:,8]*z,z*(2*x[:,12]-1),m/(1+m.sum(1)[:,None]),z[:,None]*m/(1+m.sum(1)[:,None])))
    baseline=x[:,4]+x[:,5]*m.sum(1)/(1+m.sum(1))
    old=expit(baseline)
    evidence=n/(1+n);evidence[rest]=1.
    # Shift the conditional teacher distribution separately for each training click.
    logits=logit(y.clip(.0001,.9999))
    weights=np.zeros(len(x))
    label=np.zeros(len(x))
    roots=[]
    for k in range(90):
        idx=slice(np.searchsorted(v,k),np.searchsorted(v,k+1))
        l=logits[idx]; u=old[idx]; w=evidence[idx]; p=pattern[idx]
        alpha=w*(p==1)
        left,right=-25.,25.
        for _ in range(26):
            mid=(left+right)/2
            if alpha@(expit(l+mid)-u)>0:right=mid
            else:left=mid
        roots.append((left+right)/2)
        label[idx]=.5*(u+expit(l+roots[-1]))
        count=np.bincount(p,(w>0).astype(float)); normalized=w/count[p].clip(1)
        weights[idx]=normalized/max(1,normalized.sum())
    label[rest]=old[rest]
    obj=dict(scene=stim['scene'],teacher=stim['teacher'],pulses=len(stim['records']),
             decisions=sum(r['decisions']for r in stim['records']),logged=len(x),valid=obs['valid'],
             offset_median=np.median(roots),x_sha=stim['trace'])
    stim_rows=[]
    for pattern_id,(amp,lag,src)in enumerate(stim['m']['patterns']):
        r=[t for t in stim['records']if t['pattern']==pattern_id]
        stim_rows.append(dict(scene=stim['scene'],teacher=stim['teacher'],amplitude=amp,interval=lag,sources=src,
                              **{k:sum(t[k]for t in r)for k in ('decisions','events','same','cross','stop','wait','terminal','n')}))
    assert stim_rows[0]['same']+stim_rows[0]['cross']==0
    for name in ('wbCentered','wbCheck'):
        b=params['params'][name]
        q=np.r_[b['b'],b['w']];local=np.array(b['soma'])
        u=baseline+H@q+local[addr]
        ref=aggregate(x,z,addr,b,q[10:],x[:,19],m)
        assert np.max(np.abs(ref['voltage']-u))<1.e-10
        w=weights.copy()
        if name=='wbCheck':w[v%6==5]=0
        assert abs(w.sum()-(90 if name=='wbCentered'else 75))<1.e-6
        g=w*(expit(u)-label)
        grad=np.r_[q+H.T@g,local+np.bincount(addr,g,minlength=len(local))]
        loss=w@(np.logaddexp(0,u)-label*u)+.5*(q@q+local@local)
        info=params['stats'][name]
        assert abs(loss-info['objective'])<1.e-6 and abs(grad).max()<2.e-5,(key,name,loss,info['objective'],abs(grad).max())
        T=H.T@((w*expit(u)*expit(-u))[:,None]*H)
        obj.update({name+'_grad':abs(grad).max(),name+'_loss':loss,name+'_rank':np.linalg.matrix_rank(T),
                    name+'_coupling':np.linalg.norm(T[:10,10:]),name+'_condition':np.linalg.cond(T)})
    # Hold 15 sources and all their interventions out of the new estimator.
    # Probe the same recorded receiver just before its decision.
    valid=(v%6==5)&(pattern==1)&(n>0)
    X=x[valid]; A=addr[valid];Y=y[valid];M=m[valid]
    scale=evidence[valid];vv=v[valid];scale/=np.bincount(vv,scale)[vv]
    assert len(np.unique(vv))==15
    mean=lambda a:np.average(a,weights=scale)
    b=params['params']['wbCheck']
    W=np.r_[b['w']]
    rho=X[:,19:20]
    def event(e):return aggregate(X,X[:,6],A,b,W,rho,e)
    ref=event(M);active=ref['fire']
    assert not np.any(ref['stop']&active)
    for k,a in [('old',baseline[valid]),('fit',ref['voltage'])]:
        obj[k+'_nll']=mean(np.logaddexp(0,a)-Y*a)
        obj[k+'_risk']=mean((expit(a)-Y)**2)
        obj[k+'_missed_mass']=mean(Y*(a<0))
        obj[k+'_extra_mass']=mean((1-Y)*(a>=0))
    assert abs(obj['fit_nll']-params['stats']['wbCheck']['fit_nll'])<1e-8
    experiments=[]
    instant=M[:,:3]+M[:,3:];zero=instant*0
    def measure(label,mat):
        r=event(mat)
        experiments.append(dict(scene=stim['scene'],teacher=stim['teacher'],experiment=label,observations=len(X),
           fired=mean(r['fire']),same=mean(r['same']),cross=mean(r['cross']),hard=mean(r['stop']),
           wait=mean(~r['fire']&~r['stop']),flip=mean(r['fire']!=active),
           gained=mean(r['fire']&~active),lost=mean(~r['fire']&active),
           change=int(np.sum(r['fire']!=active)),missed_mass=mean(Y*~r['fire']),extra_mass=mean((1-Y)*r['fire'])))
    for tago,T in [('recorded',M),('zero',M*0),('half',M*.5),('double',M*2),
                   ('no_prompt',M*[0,1,1,0,1,1]),('no_same_addr',M*[1,0,1,1,0,1]),
                   ('no_cross_addr',M*[1,1,0,1,1,0]),('ignore_memory',M*[1,1,1,0,0,0]),
                   ('merge',np.c_[instant,zero]),('gap1',np.c_[.5*instant,.5*rho*instant]),
                   ('gap3',np.c_[.5*instant,.5*rho**3*instant])]:
        measure(tago,T)
    obj['hold_rows']=len(X);obj['zero_support']=int((evidence==0).sum())
    obj['tested_cross']=int(ref['cross'].sum())
    # Keep a bounded unpicked sample from each field for offline counterfactual checks.
    ids=np.arange(0,len(X),max(1,len(X)//384))[:384]
    dst=ROOT/f'evidence/{key}.npz'
    with dst.open('wb')as f:
        np.savez_compressed(f,x=X[ids].astype('f'),addr=A[ids].astype('u2'),teacher=Y[ids].astype('f'),
                            voltage=ref['voltage'][ids],fire=active[ids],hard=ref['stop'][ids])
    return obj,stim_rows,experiments
if __name__=='__main__':
    import pandas as pd
    with ThreadPoolExecutor(4)as pool:
        result=list(pool.map(compute,sorted(p.stem for p in (S/'models').glob('*.json'))))
    save('training.csv',[r[0]for r in result]);save('trials.csv',[item for r in result for item in r[1]])
    save('interventions.csv',[i for r in result for i in r[2]])
    f=pd.read_csv(ROOT/'interventions.csv')
    f.groupby('experiment').mean(numeric_only=True).to_csv(ROOT/'effect.csv')
    g=pd.read_csv(ROOT/'training.csv')
    print(g[['pulses','decisions','logged','valid','hold_rows','tested_cross']].sum())
    print(g[['old_nll','fit_nll','old_risk','fit_risk','old_missed_mass','fit_missed_mass','old_extra_mass','fit_extra_mass']].mean())
    print(g[['wbCentered_grad','wbCentered_rank','wbCentered_coupling','wbCentered_condition']].agg(['min','max']))
    print(f.groupby('experiment')[['fired','same','cross','hard','flip']].mean())

