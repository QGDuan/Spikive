"""Check the constrained runs against matched steps of the protected family control."""
import json,argparse
import numpy as np
import pandas as pd
from budget_archive import OUT,LOOPS,TAG
from native_archive import NEW
from export21 import J
from data15 import sha
from audit21 import output

def read(p):
    return json.loads(p.read_text())

def paired(arm):
    k=LOOPS[arm]
    p=OUT/arm
    j=read(p/'run.json')
    prev=read(NEW/(TAG+'.json'))
    assert j['steps']==k
    for name in ('scene','teacher','train','config','train_grids','extent','initial_feature','source'):
        assert j[name]==prev[name]
    assert j['trajectory']==sha((p/'trajectory.csv').read_bytes())
    assert j['script']==sha((J/'budget21.py').read_bytes()) and j['budget']==sha((J/'budget.py').read_bytes())
    ctl=pd.read_csv(NEW/(TAG+'.csv'))
    ctl=ctl[ctl.step<=k]
    data=pd.read_csv(p/'trajectory.csv')
    assert data.view.tolist()==ctl.view.tolist() and data.step.tolist()==ctl.step.tolist()
    assert data.reset.tolist()==ctl.reset.tolist()
    assert np.isfinite(data).all().all()
    assert abs(data.total.iloc[0]-ctl.total.iloc[0])<1e-6
    n=int(ctl.n_in.iloc[0])
    assert np.all(data.live_uids==n)
    assert (data.active<=n).all() and (data.area_limited<=data.active).all()
    assert data.max_usage.max()<1.0001 and data.min_gain.min()>=0 and data.min_gain.max()<=1.
    assert np.array_equal(data.n_out.iloc[:-1],data.n_in.iloc[1:])
    assert np.array_equal(data.n_out,data.n_in+data.cloned+data.split_parents-data.pruned)
    assert np.array_equal(data.appended,(data.cloned+2*data.split_parents).cumsum())
    assert np.array_equal(data.deletions-data.saved,(data.pruned+data.split_parents).cumsum())
    active=data[(data.cloned+data.split_parents+data.pruned)>0]
    assert active.step.tolist()==list(range(600,15000,100))
    arch=read(p/'archive.json')
    assert arch['variant']==arm and arch['live_uids']==n and arch['n']==int(data.n_out.iloc[-1])
    assert sha((p/(TAG+'.zst')).read_bytes())==arch['sha']
    assert (J/'logs'/f'cold_{arm}.log').read_text().strip().split()==[arm,arch['ply_sha']]
    parent=read(p/'support.json')
    assert parent['live']==n and parent['lost']==0 and parent['points']==arch['n']
    for key in ('mass_fraction','peak_fraction'):
        assert abs(parent[key]-data[key].iloc[-1])<1.e-5
    assert max(parent['area_max'],parent['peak_max'])<1.0001
    raw=pd.read_csv(p/'frames.csv')
    assert len(raw)==49 and set(raw.view)==set(range(49))
    assert set(raw[raw.split=='optimized'].view)==set(j['train'])
    assert raw.adjoint_error.max()<5.e-5 and np.isfinite(raw.select_dtypes('number')).all().all()
    grouped=raw.groupby(['split','arm']).mean(numeric_only=True).drop(columns=['view']).reset_index()
    output(p/'summary.csv',grouped,False)
    held=raw[raw.split=='held']
    for v,r in j['separate_measurements'][str(k)].items():
        x=held[held.view==int(v)].iloc[0]
        assert max(abs(x[name]-value)for name,value in r.items())<1.e-5
    summary=dict(arm=arm,steps=k,clones=int(data.cloned.sum()),splits=int(data.split_parents.sum()),
                culled=int(data.pruned.sum()),veto=int(data.saved.iloc[-1]),live=n,physical=arch['n'],
                low_peak=parent['low_peak'],max_rows=parent['peak_rows'],
                peak_fraction=parent['peak_fraction'],mass_fraction=parent['mass_fraction'],
                largest_observed_ratio=data.max_usage.max(),
                sample_mean_active=float(data.active.mean()),sample_mean_area_limited=float(data.area_limited.mean()),
                seconds=data.seconds.iloc[-1],peak_mib=data.peak_reserved_mib.max())
    trace=[]
    for i,views in j['separate_measurements'].items():
        assert set(views)==set(prev['separate_measurements'][i]) and len(views)==6
        z=pd.DataFrame(views).T.mean().to_dict()
        row=data[data.step==int(i)].iloc[0]
        trace.append(dict(step=int(i),n=int(row.n_out),active=int(row.active),mass_fraction=row.mass_fraction,
                          peak_fraction=row.peak_fraction,**z))
    return summary,trace

def check(prefix=False,save=False):
    for line in (OUT/'lock.sha256').read_text().splitlines():
        key,f=line.split('  ',1)
        assert sha((J/f).read_bytes())==key
    constrained=['Budget15'] if prefix else ['Budget15','Budget30']
    summary=[]
    earlier=None
    for a in constrained:
        r,trace=paired(a)
        if earlier is not None:
            assert earlier==trace[:len(earlier)]
            u,v=[read(OUT/m/'archive.json')for m in constrained]
            for key in ['n','u16_ids','feature_sha','root_ids']:
                assert u[key]==v[key]
        earlier=trace
        summary.append(r)
    title='interim' if prefix else 'paired'
    output(OUT/f'{title}_counts.csv',pd.DataFrame(summary),save)
    output(OUT/f'{title}_held.csv',pd.DataFrame(trace),save)
    ref=pd.read_csv(NEW/'arm_by_split.csv')
    diag=pd.read_csv(NEW/'concentration.csv')
    sources=['D19','Protected15','Budget15']+([] if prefix else ['Protected30','Budget30'])
    comparison=[]
    for name in sources:
        if name in constrained:
            phase=pd.read_csv(OUT/name/'summary.csv')
            c=read(OUT/name/'support.json')
        else:
            phase=ref[ref.arm==name]
            c=diag[diag.arm==name].iloc[0]
        held=phase[phase.split=='held'].iloc[0]
        row=dict(arm=name,train_psnr=phase[phase.split=='optimized'].iloc[0].psnr,
                 other_psnr=phase[phase.split=='other_train'].iloc[0].psnr,
                 held_psnr=held.psnr,held_ssim=held.ssim,alpha=held.alpha,coverage=held.coverage,
                 feature_error=held.relative_feature_error,visible_recall=held.visible_recall,
                 shared_mass=held.shared_mass,top1=c['peak_optical'],top10=c['optical_top10'],
                 effective=c['effective_optical'])
        comparison.append(row)
    frame=pd.DataFrame(comparison)
    output(OUT/f'{title}_comparison.csv',frame,save)
    print(pd.DataFrame(summary).to_string(index=False))
    print(frame.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prefix',action='store_true')
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    check(a.prefix,a.save)
