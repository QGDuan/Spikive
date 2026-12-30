"""Audit topology accounting, UID ownership, checkpoints and 49-view rerender."""
import argparse,json,shutil
import numpy as np
import pandas as pd
from audit21 import output
from native_archive import NEW,OLD,TAG,S,T,R,load
from export21 import J
from data15 import sha

MODELS=['D19','Native30','Protected15','Protected30','Projected30']
def js(path):
    return json.loads(path.read_text())

def archive(arm):
    folder=OLD if arm=='Native30' else NEW/arm
    a=js(folder/'archive.json')
    assert (a['scene'],a['teacher'],a['variant'])==(S,T,arm)
    assert sha((folder/(TAG+'.zst')).read_bytes())==a['sha']
    return a

def check(save=False,recover=False):
    if save:
        for ext in ('.json','.csv'):
            p=R/'native'/(TAG+ext)
            out=NEW/(TAG+ext)
            if out.exists():
                assert p.read_bytes()==out.read_bytes()
            else:
                shutil.copyfile(p,out)
    j=js(NEW/(TAG+'.json'))
    prev=js(OLD/(TAG+'.json'))
    for k in ('scene','teacher','steps','source','train','train_grids','config','fixed','extent','initial_feature'):
        assert j[k]==prev[k],k
    assert not j['fixed'] and j['steps']==30000
    assert sha((J/'native21.py').read_bytes())==j['script'] and sha((J/'lineage.py').read_bytes())==j['identity']
    assert sha((NEW/(TAG+'.csv')).read_bytes())==j['trajectory']
    trial=pd.read_csv(NEW/(TAG+'.csv'))
    old=pd.read_csv(OLD/(TAG+'.csv'))
    assert trial.step.tolist()==[1]+list(range(100,30001,100))==old.step.tolist()
    assert trial.view.tolist()==old.view.tolist() and np.isfinite(trial).all().all()
    initial=int(trial.iloc[0].n_in)
    assert np.all(trial.live_uids==initial)
    assert np.array_equal(trial.n_out.iloc[:-1],trial.n_in.iloc[1:])
    assert np.array_equal(trial.n_out,trial.n_in+trial.cloned+trial.split_parents-trial.pruned)
    assert np.array_equal(trial.appended,(trial.cloned+2*trial.split_parents).cumsum())
    assert np.array_equal(trial.deletions-trial.saved,(trial.pruned+trial.split_parents).cumsum())
    assert trial[trial.reset==1].step.tolist()==[3000,6000,9000,12000]
    active=trial[(trial.cloned+trial.split_parents+trial.pruned)>0]
    assert active.step.tolist()==list(range(600,15000,100))
    stats=dict(before=initial,cloned=int(trial.cloned.sum()),split_parents=int(trial.split_parents.sum()),
               culls=int(trial.pruned.sum()),veto_events=int(trial.saved.iloc[-1]),
               after=int(trial.n_out.iloc[-1]),live=initial,events=len(active),resets=int(trial.reset.sum()),
               peak_mib=float(trial.peak_reserved_mib.max()),seconds=float(trial.seconds.iloc[-1]))
    out=archive('Protected30')
    halfway=archive('Protected15')
    assert out['ply_sha']==j['export']['ply_sha'] and out['feature_sha']==j['final_feature']
    assert out['u16_ids']==j['parent'] and out['n']==stats['after']
    assert out['u16_ids']==halfway['u16_ids'] and out['n']==halfway['n']
    assert out['feature_sha']==halfway['feature_sha'] and out['live_uids']==halfway['live_uids']==initial
    proj=js(NEW/'projection.json')
    projected=archive('Projected30')
    assert sha((J/'projection21.py').read_bytes())==proj['script']
    assert projected['ply_sha']==proj['export']['ply_sha'] and proj['final']==out['ply_sha']
    assert j['train']==proj['train'] and j['source']==proj['base']
    assert projected['n']==initial+proj['splits'] and proj['restored']+proj['splits']==initial
    assert projected['live_uids']==initial
    if recover:
        for arm in MODELS[1:]:
            h,x,ids=load(arm)
            print('Verified cold replay',arm,len(x),len(np.unique(ids)))
    frames=pd.read_csv(NEW/'all_frames.csv')
    assert len(frames)==245 and set(frames.arm)==set(MODELS)
    assert not frames.duplicated(['arm','view']).any()
    assert np.isfinite(frames.select_dtypes('number')).all().all()
    assert frames.adjoint_error.max()<5e-5
    means=frames.groupby(['split','arm']).mean(numeric_only=True).drop(columns=['view']).reset_index()
    output(NEW/'arm_by_split.csv',means,False)
    for arm,g in frames.groupby('arm'):
        assert set(g.view)==set(range(49))
        assert set(g[g.split=='optimized'].view)==set(j['train'])
        assert g.groupby('split').size().to_dict()==dict(held=6,optimized=15,other_train=28)
    uid=pd.read_csv(NEW/'uid_support.csv')
    assert uid.arm.tolist()==MODELS
    assert np.all(uid.live+uid.lost==initial)
    for _,r in uid.iterrows():
        if r.arm!='D19':
            assert r.points==archive(r.arm)['n']
    assert uid[uid.arm!='Native30'].lost.sum()==0
    keys=['psnr','ssim','alpha','coverage']
    a0=pd.read_csv(OLD/'held.csv')
    seed=a0[a0.step==0]
    raw=[seed]
    for step,views in j['separate_measurements'].items():
        assert set(map(int,views))==set(seed.view)
        raw.append(pd.DataFrame([dict(step=int(step),view=int(v),**m) for v,m in views.items()]))
    allheld=pd.concat(raw,ignore_index=True)
    assert len(allheld)==48
    for arm,step in [('D19',0),('Native30',30000),('Protected15',15000),('Protected30',30000)]:
        history=a0 if arm=='Native30' else allheld
        values=frames[(frames.arm==arm)&(frames.split=='held')].sort_values('view')
        ref=history[history.step==step].sort_values('view')
        assert np.allclose(values[keys],ref[keys],rtol=0,atol=1.e-5)
    q=allheld.groupby('step')[keys].mean().reset_index()
    q['points']=[initial if i==0 else int(trial[trial.step==i].iloc[0].n_out) for i in q.step]
    output(NEW/'held.csv',allheld,save)
    output(NEW/'summary.csv',q,save)
    output(NEW/'counters.csv',pd.DataFrame([stats]),save)
    print('Native counters',stats)
    print(q.to_string(index=False))
    print(means[means.split=='held'][['arm','psnr','ssim','coverage','relative_feature_error','visible_recall','shared_mass']].to_string(index=False))
    print('Projected pairs',proj['splits'],'of',initial,'sources.',proj['restored'],'exact restorations')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    p.add_argument('--recover',action='store_true')
    a=p.parse_args()
    check(a.save,a.recover)
