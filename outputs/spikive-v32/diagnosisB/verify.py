"""V32B local CPU audit. Verify archived model/runtime consistency, intervention arithmetic and held-path isolation."""
from pathlib import Path
from hashlib import sha256
import argparse,json
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent;T=D.parent
def read(path):return json.loads(path.read_bytes())
def digest(path):return sha256(path.read_bytes()).hexdigest()
def run():
    lock=read(T/'lockB.json')
    assert len(lock['archive'])==len(lock['runtime'])==28
    for f,h in lock['files'].items():
        if f.startswith('code/')or f=='retrain/config.json':assert digest(T/f)==h
    summaries=[];details=[];controls=[]
    for s,h in lock['archive'].items():
        f=read(D/f'work/{s}.json')
        z=f['meta']
        assert z['scene']==s and z['archive']==h==digest(T/f'retrain/models/{s}.json')
        assert z['runtime']==lock['runtime'][s]==digest(T/f'runtimeB/{s}.json')
        summaries.append(z);details.extend(f['rows']);controls.extend(f['controls'])
    variants=pd.DataFrame(controls).sort_values(['scene','arm']).reset_index(drop=True)
    assert variants[['loss_error','target_error','balance_error','grad_err']].max().max()<1.e-7
    frame=pd.DataFrame(summaries).sort_values('scene').reset_index(drop=True)
    long=pd.DataFrame(details).sort_values(['scene','drop','group']).reset_index(drop=True)
    assert frame.law.nunique()==1 and frame.seeds.sum()==896
    assert frame[['loss_error','target_error','balance_error','grad_err']].max().max()<1.e-7
    assert (frame.used_mib<=2910).all()
    assert (long.inhibited>=long.robust_inhibited).all()and (long.assisted>=long.robust_assisted).all()
    assert (long.lower>=long.robust_inhibited).all()and (long.higher>=long.robust_assisted).all()
    assert (long.spikes>=long.assisted).all()and (long.rows-long.spikes>=long.inhibited).all()
    group=long.groupby(['drop','group']).sum(numeric_only=True)
    group['inhibition_scenes']=(long.inhibited>0).groupby([long['drop'],long.group]).sum()
    group['assistance_scenes']=(long.assisted>0).groupby([long['drop'],long.group]).sum()
    assert (group.loc[('launch','later'),['lower','higher','inhibited','assisted']]==0).all()
    assert (group.loc[('crossB','unpaired'),['lower','higher','inhibited','assisted']]==0).all()
    assert (group.xs('all',level='group').rows==frame.rows.sum()).all()
    if frame.law.iloc[0]!='linear':assert (group.loc[('surface','all'),['higher','assisted']]==0).all()
    independent=long.set_index(['scene','drop','group']).sort_index()
    split=lambda k:independent.xs(k,level='group')
    for x,y in [('first','later'),('paired','unpaired'),('delayed','one_tick')]:
        pd.testing.assert_frame_equal(split('all'),split(x)+split(y),rtol=1.e-8,atol=1.e-8)
    for k in long['drop'].unique():
        assert np.array_equal(split('all').xs(k,level='drop').rows,frame.rows)
    print('Prepared sample',lock.get('training'))
    print('Reactivated sample',frame[['seeds','rows','edges','launch','mismatch','paired']].sum().to_dict())
    print('Law',frame.law.unique(),'largest errors',frame[['loss_error','target_error','balance_error','grad_err']].max().to_dict())
    print('Positive coefficients', (frame[['crossW','crossB','surface','span','context','first_gain']]>0).sum().to_dict())
    print(group.xs('all',level='group')[['inhibited','assisted','robust_inhibited','robust_assisted']].to_string())
    return [('arms',variants),('audit',frame),('events',long),('totals',group.reset_index())]
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args()
    for name,data in run():
        path=D/(name+'.csv')
        if args.export:data.to_csv(path,index=False,mode='x')
        pd.testing.assert_frame_equal(data,pd.read_csv(path),rtol=1.e-8,atol=1.e-8,check_dtype=False)
    print('PASS | sealed archives, training-only incident replay, coefficient interventions')
