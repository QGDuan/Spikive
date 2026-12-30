"""Descriptive dependence and soft-label fit audit, never an evaluation set.
Compare the full head to the address-moment ablation with the same design rows."""
from fit21 import *
import pandas as pd
D=J/'theory'
def run(tag):
    info=meta(J/f'models/{tag}')
    with np.load(L/f'fit/{tag}.npz')as f:
        x=f['x'].astype('d');h=f['h'].astype('d');group=f['code']
        conf=f['conf'].astype('d');y=f['y'].astype('d')
        w=f['wt']*conf/(1+conf)
        w/=w.sum(1,keepdims=True).clip(1)
        active=f['out']>0
        target=calibrated(y,w*1e5,active,'Harmonic')
    with np.load(L/f'fit/{tag}.radial.npz')as f:
        rx=f['x'].astype('d');rh=f['h'].astype('d')
    k=len(x);ix=group[None,:]+np.arange(k)[:,None]*K
    mass=np.bincount(ix.ravel(),weights=w.ravel(),minlength=k*K).reshape(k,K)
    def corr(a,b):
        da=a-(mass*a).sum()/mass.sum();db=b-(mass*b).sum()/mass.sum()
        return float((mass*da*db).sum()/np.sqrt((mass*da**2).sum()*(mass*db**2).sum()).clip(1e-12))
    out=[]
    for label,name in [('U21','RadialHarmonic'),('NoMoment21','RadialHarmonicZNoCam')]:
        mod=info['fits'][name];p=np.asarray(mod['params'])
        z=x@p[:21]+rx@p[26:28];v=z[:,group]+h@p[21:26]+rh@p[28:]
        mse=(expit(v)-target)**2
        # Same stimulus and observation are used here for fitting. Report this
        # only as in-sample calibration, never as independent validation.
        err=lambda mask:float((w*mask*mse).sum()/(w*mask).sum().clip(1e-12))
        out.append(dict(field=tag,arm=label,stimuli=k,supervised=int((w.sum(1)>0).sum()),
            corr_p_c=corr(x[:,:,6],x[:,:,9]),corr_flow_echo=corr(x[:,:,13],x[:,:,18]),
            weight_forward=p[6],weight_camera=p[9],weight_symmetric=p[10],weight_echo=p[18],
            direct=p[11],delayed=p[12],shared=p[13],intercept=p[0],age=p[23],
            initial=mod['initial'],final=mod['final'],gradient=mod['residual'],release=mod['release'],
            brier=err(1),unseen_brier=err(h[:,:,3]==0),seen_brier=err(h[:,:,3]>0)))
    return out
if __name__=='__main__':
    with ThreadPoolExecutor(4)as pool:
        allrows=list(pool.map(run,sorted(f.stem for f in (J/'models').glob('*.json'))))
    a=pd.DataFrame([r for rows in allrows for r in rows])
    a.to_csv(D/'dependence.csv',index=False)
    print(a.groupby('arm')[['supervised','corr_p_c','corr_flow_echo','brier','unseen_brier','seen_brier','initial','final']].median().to_string())
    b=a.pivot(index='field',columns='arm',values='brier')
    print((b.U21<b.NoMoment21).sum(),len(b))
    print(a.query('arm=="U21"').supervised.sum())

