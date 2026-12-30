"""All arithmetic here uses original, unscored real stimulus prefixes and scipy. No model is fitted."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json
from scipy.special import expit
T=Path(__file__).resolve().parent;V=T.parent
names='b pair G rho edge emit context crossW crossB span surface launch inhibit adapt neighbors'.split()
def corr(x,y):
    x=x-x.mean();y=y-y.mean()
    return float(x@y)/max(np.sqrt(x@x*(y@y)),1.e-20)
def demean(x,g):
    _,i=np.unique(g,return_inverse=True)
    return x-(np.bincount(i,weights=x)/np.bincount(i))[i]
def check(s,stage,arm,cache=None):
    cfg=json.loads((V/f'{stage}/models/{s}.json').read_bytes())
    f=cfg['fit'][arm];m=cfg['models'][arm];design=f['design']
    assert f['mode'] in ('V33','NoTime','NoLocal') and m['angle']=='radius' and m['law']=='negative'
    with np.load(T/f'work/traces/{s}.npz')as z:r={k:z[k]for k in z.files}
    for field in r.pop('_double',()):r[field]=r[field].astype('f8')
    N=len(r['debt']);assert N==cfg['trace']['rows'] and r['num'].sum()==cfg['trace']['edges']
    K=r['num'];red=lambda x:np.add.reduceat(x,K.cumsum()-K)
    x=r['kernel'];paired=r['both'];seen=r['vis'];ok=r['observed']
    goal_syn=expit(r['syn_y']+r['wrep_y']);goal_src=expit(r['src_y'])
    proj=paired*x
    i=(proj*goal_syn).sum(1)/np.maximum(proj.sum(1),1.e-10)*goal_src*seen
    M=red(i);neutral=.5
    if design.get('neutral')=='event':neutral=(i/(1+i))[seen].mean()
    if design.get('neutral')=='local':neutral=red(i/(1+i))/K
    z=r['angles_y'][:,1];surf=np.minimum(r['local_y'],0.)
    if design.get('balance'):
        share=design.get('share')
        weight=expit(z*(2. if share=='mass'else 1.))if share else np.ones_like(z)
        surf=surf-weight*surf.mean()/weight.mean()
    goal=r['y']+M/(1+M)-neutral+r['cs_y']*design['pair']+surf*design['edge']+r['near_y']*design.get('neighbor',0.)
    assert design['scale']==0
    d=design.get('current',.5)
    change=design['cost']*(d*r['debt_y']+(1-d)*r['delay_y'])
    target=expit(goal+change*design.get('refund',0.))
    mid=expit(goal-change*(1.-design.get('refund',0.)))
    fine=expit(goal-change*(design['fine']-design.get('refund',0.)))
    assert abs(target.mean()-f['target'])<1.e-7
    syn=m['edge']*r['syn']+m['crossW']*r['wrep'];src=m['emit']*r['src']
    pulse=(expit(syn)*x).sum(1)*expit(src)*np.power(m['rho'],r['age'])
    running=red(pulse)
    b=m['b']+m['pair']*(r['x']-r['c'])+m['context']*r['z']+m['crossB']*r['cross']
    b+=m['span']*r['angles'][:,1]+m['surface']*np.minimum(r['surface'],0.)+m['neighbors']*r['near']+m['launch']*r['launch']
    U=b+m['G']*running/(1+running)
    params=np.asarray([m['inhibit'],m['adapt'],m['fine_local'],m['fine_adapt']])
    X=np.c_[r['debt'],r['delay']]
    XM=np.c_[X,np.zeros_like(X)]
    XP=np.c_[X,X]
    M=U-XM@params;Q=U-XP@params
    def ce(x,y):return (np.logaddexp(0.,x)-y*x).mean()
    total=(ce(U,target)+ce(M[ok],mid[ok])+ce(Q[ok],fine[ok]))/3.
    total+=ce(syn[paired],goal_syn[paired])+ce(src[seen],goal_src[seen])+.5*sum(m[k]**2 for k in names+['fine_local','fine_adapt'])/N
    err=abs(total-f['loss']);assert err<1.e-7,(s,err)
    def slice_loss(h):
        return (ce((U-XM@h)[ok],mid[ok])+ce((U-XP@h)[ok],fine[ok]))/3.+.5*h@h/N
    def gradient(h):
        u=expit(U-XM@h);v=expit(U-XP@h)
        return (XM[ok].T@(mid-u)[ok]+XP[ok].T@(fine-v)[ok])/(3.*ok.sum())+h/N
    g=gradient(params)
    g0=[gradient(params*(1-z))[i]for i,z in enumerate(np.eye(4))]
    approx=np.array([(slice_loss(params+e)-slice_loss(params-e))/2.e-5 for e in np.eye(4)*1.e-5])
    assert np.max(abs(g-approx))<1.e-8
    P=expit(Q[ok]);R=expit(M[ok])
    I=(XM[ok].T@((R*(1-R))[:,None]*XM[ok])+XP[ok].T@((P*(1-P))[:,None]*XP[ok]))/(3.*ok.sum())
    vals=np.linalg.eigvalsh(I)
    assert vals[0]>0
    late=(r['clock']>1)&ok
    clocks=r['clock'][late];probe=r['probe_seed'][late]
    a=r['delay'][late];y=r['delay_y'][late];dc=r['debt'][late]
    assert np.all(r['delay'][r['clock']==1]==0)
    if cache is not None:cache[arm]=dict(ok=ok,U=U,mid=M,fine=Q,truth_mid=mid,truth_fine=fine,design=X,clock=r['clock'],params=params)
    return dict(scene=s,arm=arm,N=N,observed=int(ok.sum()),later=int(late.sum()),events=int(K.sum()),
      source_sha=cfg['source']['token'],loss_error=err,fd_error=np.max(abs(g-approx)),
      inhibit=params[0],adapt=params[1],fine_local=params[2],fine_adapt=params[3],
      zero_fine_local=g0[2],zero_fine_time=g0[3],grad_fine_local=g[2],grad_fine_time=g[3],d_local=g[0],d_clock=g[1],zero_local=g0[0],zero_clock=g0[1],
      lambda_min=vals[0],lambda_max=vals[-1],condition=vals[-1]/vals[0],cross=I[0,1]/np.sqrt(I[0,0]*I[1,1]),
      corr_delay=corr(a,y),corr_clock_removed=corr(demean(a,clocks),demean(y,clocks)),
      corr_seed_removed=corr(demean(a,probe),demean(y,probe)),corr_debt=corr(dc,r['debt_y'][late]),
      corr_both=corr(a,dc),local_given_temporal=np.mean(dc),delay_mean=np.mean(a),
      shift_activation=float((expit(Q[ok])-expit(U[ok])).mean()))
if __name__=='__main__':
    stage,arm=sys.argv[1:3];assert stage in ('triple','learn')
    paths=sorted((T/'work/traces').glob('*.npz'));assert len(paths)==28
    rows=[check(f.stem,stage,arm)for f in paths]
    a=pd.DataFrame(rows)
    print(a.select_dtypes(include='number').agg(['min','mean','max']).T.round(7).to_string())
    print('positive, g0<0',[(k,(a[k]>0).sum(),(a[lab]<0).sum())for k,lab in [('inhibit','zero_local'),('adapt','zero_clock'),('fine_local','zero_fine_local'),('fine_adapt','zero_fine_time')]])
    a.to_csv(T/f'{stage}-objective.csv',index=False)

