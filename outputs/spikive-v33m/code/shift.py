"""Post-fit diagnosis only. No parameter updates or test inputs. Reuse audited CPU forward."""
import os,sys,numpy as np,pandas as pd
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'potential'))
from recompute import currents,read,digest,D,M,auc,rates,levels
records=[];sizes=[];err=[]
for s in sorted(read(M/'lock.json')['weights']):
    base=read(M/f'runtime/{s}.json')['models']
    with np.load(D/f'prefix/{s}.npz') as q:r={k:q[k]for k in q.files}
    src,idx=r['source_index'],r['idx']
    with np.load(D/f'labels/{s}.npz')as z:
        den=z['den'][src,idx];ok=den>0
        truth=z['yes'][src,:,idx][ok]/den[ok,None]
    x=D/f'contrast/{s}.npy';assert digest(x)==read(M/f'qa/contrast/{s}.json')['sha']
    x=np.load(x).astype(float)
    y=truth[:,3]
    ids=src[ok];counts=np.bincount(ids)
    groups=[np.flatnonzero(ids==i) for i in np.unique(ids)]
    eligible=[g for g in groups if 0<y[g].sum()<len(g)]
    def score(tag,u):
        fprx,fpr,ce=rates(u,y)
        avg=float(np.mean([auc(y[g],u[g]) for g in eligible]))
        records.append(dict(scene=s,model=model,branch=key,trace=tag,error_stop=fprx,error_pass=fpr,ce=ce,auc=auc(y,u),within=avg,active=np.mean(u>=0),prefixes=len(y),prompts=len(eligible)))
    for key,model in zip('UTMD',['V33','V33Top','V33M','V33D']):
        u=currents(base[model],r)['middle']['voltage'][ok]
        score('baseline',u)
        o=read(M/f'channel_models/{key}/{s}.json')
        for model,p in o['models'].items():
            k=len(p['beta']);b=np.array(p['beta'])
            term=x.reshape(len(x),k,-1).mean(2)@(b/np.sqrt(k))
            outputs=currents(p,r)
            assert abs(((outputs['whole']['voltage']+term)>=0).mean()-o['fit'][model]['active'])<1.e-10
            if key in ('T','M'):
                logit=np.column_stack([(outputs[lev]['voltage']+term)[ok] for lev in levels])
                target=truth[:,[3]*3 if key=='T' else [0,3,2]]
                loss=(np.logaddexp(0,logit)-logit*target).mean()
                err.append(abs(loss-o['fit'][model]['mask']['final']['loss']))
            z=outputs['middle']['voltage'][ok]
            t=term[ok]
            mean=(np.bincount(ids,weights=t)/counts.clip(min=1))[ids]
            strength=b*b
            sizes.append(dict(scene=s,branch=key,model=model,k=k,sd=np.std(t),mean=np.mean(t),frac_between=np.var(mean)/max(np.var(t),1.e-14),l2=np.linalg.norm(b),effective=(strength.sum()**2)/max(strength@strength,1.e-14),positive=int((b>0).sum()),within_sd=np.std(t-mean),flips=((z>=0)!=(z+t>=0)).mean()))
            for tag,v in [('full',z+t),('omit',z),('click_mean',z+mean),('center',z+(t-mean)),('term',t)]:
                score(tag,v)
assert max(err)<1.e-9
print('max CE difference',max(err))
out=Path(os.environ.get('V33M_METRICS',M/'metrics'))
for label,rows,keys in [('shift',records,['model','trace']),('coeff',sizes,['model'])]:
 df=pd.DataFrame(rows)
 df.to_csv(out/(label+'.csv'),index=False,float_format='%.10g')
 stats=df.groupby(keys).mean(numeric_only=True)
 stats.to_csv(out/(label+'_macro.csv'),float_format='%.10g')
 print(stats.loc[['V33','V33Top','UC576','TC576']] if label=='shift' else stats.loc[['UC576','TC576']])
