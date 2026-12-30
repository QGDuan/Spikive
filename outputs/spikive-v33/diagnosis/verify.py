"""Recompute diagnostic summaries from training-only observations. Run with --runtime after export."""
from pathlib import Path
from hashlib import sha256
import json,numpy as np,pandas as pd,sys
T=Path(__file__).resolve().parent
V=T.parent
arms=['V33','V33NoTime','V33NoLocal']
levels=['whole','middle','part']
def read(p):return json.loads(p.read_bytes())
def hashfile(p):return sha256(p.read_bytes()).hexdigest()
def verify(runtime):
    models=sorted((V/'learn/models').glob('*.json'));assert len(models)==28
    obj=pd.read_csv(T/'paired-objective.csv');assert obj.shape[0]==84
    assert obj.loss_error.max()<1.e-12 and obj.fd_error.max()<1.e-8
    assert len(obj.drop_duplicates(['arm','scene']))==84
    assert pd.read_csv(T/'replay-training.csv').groupby('scene').scene_mismatch.first().sum()==1
    traces=[];locks=[]
    if runtime:
        seal=read(V/'lock.json')
        core=['code/'+x for x in ('neuron.py','event32.cpp','event32.so','repeat.cu','repeat.so','compass.py','dendrite.py','event33.cpp','event33.so','brain.py','tri.py','train.py')]
        assert all(hashfile(V/k)==seal['code'][k] for k in core)
        assert hashfile(V/'learn/config.json')==seal['code']['learn/config.json']
    for p in models:
        cfg=read(p);s=p.stem
        frame=pd.read_csv(T/f'paired/{s}.csv')
        assert frame.scene.eq(s).all() and frame.model_sha.eq(hashfile(p)).all()
        assert set(frame.arm)==set(arms)and set(frame.level)==set(levels)
        seeds={r['seed']for r in cfg['trace']['starts']}
        assert len(seeds)==32 and set(frame.source)==seeds
        assert len(frame)==len(frame.drop_duplicates(['source','level','arm']))==288
        assert obj[obj.scene==s].source_sha.eq(cfg['source']['token']).all()
        assert not cfg['trace']['mismatch']
        assert cfg['models']['V33']==read(V/f'triple/models/{s}.json')['models']['Nested']
        for arm in arms:
            m=cfg['models'][arm];x=obj[(obj.scene==s)&(obj.arm==arm)].iloc[0]
            assert all(abs(x[k]-v)<1.e-10 for k,v in m.items()if isinstance(v,(float,int)))
        if runtime:
            path=V/f'runtime/{s}.json';c=read(path)
            assert c['source']==cfg['source'] and c['models']['V33']==cfg['models']['V33']
            assert hashfile(path)==seal['runtime'][s] and hashfile(p)==seal['archive'][s]
            locks.append(dict(lock_sha=hashfile(V/'lock.json'),scene=s,source=c['source']['token'],fit_sha=hashfile(p),runtime_sha=hashfile(path)))
        traces.append(frame)
    if locks:pd.DataFrame(locks).to_csv(T/'runtime-identity.csv',index=False)
    a=pd.concat(traces,ignore_index=True)
    assert a[['hard_error','history_hard','native_mismatch','native_history_error','nested_missing']].max().max()==0
    assert a[['weight_error','debt_error','mean_error','margin']].max().max()<=1.e-5
    assert np.all(a.touched==a.eligible+a.withheld)
    assert np.all(a.fired+1==a.reported_active)
    assert np.all(a.common+a.right_only==a.reported_active)
    assert np.all(a.common==a.earlier+a.later+a.same_tick)
    assert a[a.level=='whole'].withheld.sum()==0
    for arm in arms[1:]:
        df=lambda k:a[a.arm==k].set_index(['scene','source','level']).sort_index()
        assert np.array_equal(df('V33').reported_active.values,(df(arm).common+df(arm).left_only).values)
    assert a[a.arm=='V33NoTime'].adaptation_stop.sum()==0
    assert a[a.arm=='V33NoLocal'].local_stop.sum()==0
    cols='edges touched withheld would_jump eligible fired nested_delayed reported_history sign_error history_error native_mismatch native_history_error near_zero previous local_stop adaptation_stop both_stop if_whole_history first later_stop left_only right_only common earlier later same_tick sum_abs_shift'.split()
    def sums(group):
        g=a.groupby(group);z=g[cols].sum().astype(np.int64)
        z['sources']=g.source.size();z['common_exseed']=z.common-z.sources
        z['union']=z.left_only+z.right_only+z.common_exseed
        z['changed']=(z.left_only+z.right_only)/z.union.where(z.union>0)
        z['timing']=(z.earlier+z.later)/z.common_exseed.where(z.common_exseed>0)
        z['changed_net']=(z.right_only-z.left_only)/(z.common_exseed+z.left_only)
        z['history_rate']=z.reported_history/z.fired.where(z.fired>0)
        z['using_parent_history']=z.if_whole_history/z.eligible
        z['permitted_delete_local']=z.local_stop/z.eligible
        z['permitted_delete_time']=z.adaptation_stop/z.eligible
        z['permitted_delete_both']=z.both_stop/z.eligible
        for k in 'margin weight_error debt_error mean_error peak_mib'.split():z[k]=g[k].max()
        return z
    b=sums(['arm','level']);c=sums(['arm','level','scene'])
    show='touched eligible fired reported_history sign_error history_error if_whole_history changed timing changed_net history_rate using_parent_history permitted_delete_local permitted_delete_time'.split()
    b.to_csv(T/'paired-total.csv');c.to_csv(T/'paired-scenes.csv')
    print('actual events aggregated over training starts, no labels')
    print(b[show].round(5).to_string())
    print('equal scene means')
    macro=c.groupby(['arm','level'])[['changed','timing','changed_net','history_rate','using_parent_history','permitted_delete_local','permitted_delete_time','permitted_delete_both']].mean()
    print(macro.round(5).to_string());macro.to_csv(T/'paired-macro.csv')
    print('max',a[['peak_mib','margin','weight_error','debt_error','mean_error']].max().to_dict())
    print('all counts',a[['touched','eligible','fired','sign_error','history_error']].sum().to_dict())
    print('formal counts',a[a.arm=='V33'][cols].sum().astype(int).to_dict())
    print('runtime versions matched',len(locks),'training versions matched',len(models),flush=True)
if __name__=='__main__':verify('--runtime'in sys.argv)

