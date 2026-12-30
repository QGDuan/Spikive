"""Paired direct deletion, compensatory fit and residual effects on observed neutral training prefixes."""
from triple_objective import *
arms=('V33','V33NoTime','V33NoLocal')
def effects(path):
    s=path.stem;state={};summ=[];rows=[]
    cfg=json.loads((V/f'learn/models/{s}.json').read_bytes())
    src=json.loads((V/f'explore/models/{s}.json').read_bytes())
    tr=cfg['trace'];raw=src['trace']
    assert tr['proposal']==dict(raw['proposal'],fine_local=0.,fine_adapt=0.)
    assert tr['starts']==[dict(i,tier=2)for i in raw['starts']]
    assert cfg['source']==src['source']
    assert not tr['mismatch']
    for arm in arms:
        assert cfg['fit'][arm]['design']==cfg['fit']['V33']['design']
        rec=check(s,'learn',arm,state)
        rec['loss']=cfg['fit'][arm]['loss']
        rec.update({k:v for k,v in cfg['models'][arm].items()if isinstance(v,(float,int))})
        summ.append(rec)
    u=state['V33'];X=u['design'];ok=u['ok']
    ce=lambda a,y:np.logaddexp(0.,a)-a*y
    for level,key in [('middle','mid'),('part','fine')]:
        beta=lambda model:model['params'][:2]+(model['params'][2:]if level=='part'else 0.)
        for arm in arms[1:]:
            j=1 if arm=='V33NoTime'else 0;k=1-j
            a=state[arm]
            before,after=beta(u),beta(a)
            assert after[j]==0.
            gain=X[:,j]*before[j]
            compensation=X[:,k]*(after[k]-before[k])
            rest=a['U']-u['U']
            z=u[key];zero=z+gain
            partial=zero-compensation
            assert np.max(abs(z+gain-compensation+rest-a[key]))<1.e-10
            target=u['truth_'+key]
            assert np.array_equal(target,a['truth_'+key])
            for phase,mask in [('first',ok&(u['clock']==1)),('late',ok&(u['clock']>1)),('all',ok)]:
                if not mask.any():continue
                avg=lambda x:np.mean(x[mask])
                row=dict(scene=s,level=level,arm=arm,part=phase,n=int(mask.sum()),
                    dropped_beta=before[j],survivor=before[k],retrained=after[k],increase=after[k]-before[k],
                    gain=avg(gain),compensation=avg(compensation),rest=avg(rest),net=avg(a[key]-z),
                    base_ce=avg(ce(z,target)),baseline_rate=avg(z>=0))
                for name,q in [('delete',zero),('swap',partial),('retrain',a[key])]:
                    row[name+'_ce']=avg(ce(q,target)-ce(z,target))
                    row[name+'_shift']=avg(expit(q)-expit(z))
                    row[name+'_open']=avg((z<0)&(q>=0))
                    row[name+'_shut']=avg((z>=0)&(q<0))
                    row[name+'_changed']=avg((z>=0)!=(q>=0))
                    row[name+'_mae']=avg(abs(q-z))
                rows.append(row)
    return summ,rows
if __name__=='__main__':
    paths=sorted((T/'work/traces').glob('*.npz'));assert len(paths)==28
    total=[];raw=[]
    for p in paths:
        a,b=effects(p);total.extend(a);raw.extend(b)
    df=pd.DataFrame(total);data=pd.DataFrame(raw)
    df.to_csv(T/'paired-objective.csv',index=False)
    df.query("arm=='V33'").to_csv(T/'learn-objective.csv',index=False)
    data.to_csv(T/'effects.csv',index=False)
    print('mean coefficient and loss')
    print(df.groupby('arm')[['inhibit','adapt','fine_local','fine_adapt','launch','neighbors','surface','rho','loss']].mean().round(6).to_string())
    print('numeric errors',df.loss_error.max(),df.fd_error.max())
    print('positive parameters')
    print(df.groupby('arm')[['inhibit','adapt','fine_local','fine_adapt']].agg(lambda g:(g>0).sum()))
    print('nonzero future derivative, constrained at zero')
    print(df.groupby('arm')[['zero_local','zero_clock','zero_fine_local','zero_fine_time']].agg(lambda g:(g<0).sum()))
    mean=data.groupby(['part','level','arm'])
    fields=['dropped_beta','survivor','retrained','increase','gain','compensation','rest','net','delete_ce','swap_ce','retrain_ce','delete_changed','swap_changed','retrain_changed','delete_mae','swap_mae','retrain_mae']
    a=mean[fields].mean()
    a['n']=mean.n.sum()
    a['up']=mean.increase.agg(lambda g:(g>0).sum())
    a['offset_fraction']=a.compensation/a.gain.where(a.gain.ne(0))
    a.to_csv(T/'effects-summary.csv')
    print(a.round(5).to_string())

