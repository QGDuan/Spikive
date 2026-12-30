"""Verify stored trajectories, parameter deltas, paired measurements and intervals."""
from pathlib import Path
import json,hashlib,sys,math
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
SCENES='scan97 scan24 room bonsai lounge horse garden truck'.split()
TEACHERS='sam1 sam2 dinov3 radio'.split()
JOBS={f'{s}_{t}' for s in SCENES for t in TEACHERS}
RGB=D.parents[1]/'gsn-v19/rgb'
METRICS='psnr ssim mae edge_mae edge_f1 edge_precision edge_recall alpha coverage zero cosine'.split()
ARMS=['D19','Static20','Fixed20','Dense20','GeoFixed20','GeoDense20','Prune20']
FULL=ARMS+[a+'+R19' for a in ['D19','GeoFixed20','GeoDense20']]
def read(p):return pd.read_csv(p,encoding='utf-8-sig')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(f):return json.loads(Path(f).read_text())
def write(name,a,save,keys=None):
    path=D/name
    if save:
        a.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.14g')
    else:
        b=read(path);cols=a.columns.tolist()
        assert cols==b.columns.tolist()
        if keys:
            a=a.sort_values(keys)
            b=b.sort_values(keys)
        a,b=(x.reset_index(drop=True)for x in [a,b])
        for c in cols:
            if a[c].dtype.kind in 'fiu':
                assert np.allclose(a[c],b[c],rtol=2.e-11,atol=1.e-10,equal_nan=True), (name,c)
            else:
                assert a[c].fillna('').astype(str).tolist()==b[c].fillna('').astype(str).tolist(),(name,c)

def check_train(save,live):
    plan=js(D/'lock.json')
    assert plan['range']==list(range(600,15000,100))
    assert plan['total']==30000 and plan['batch']==1024
    assert plan['main']=='Dense20'and plan['control']=='Fixed20'
    for name,h in plan['files'].items():
        if Path(name).is_relative_to(D):assert digest(name)==h
    checkpoints=js(D/'sealed.json')
    assert set(checkpoints)==JOBS
    if live:
        close=js(D/'live/closed')
        lplan=js(D/'live/plan')
        assert set(close)==JOBS and lplan['steps']==300
        assert digest(D/'live20.py')==lplan['code'] and digest(D/'lock.json')==lplan['fit']
    run=[];geo=[]
    for tag,h in checkpoints.items():
        p=D/'metrics'/f'{tag}.json'
        row=js(p);n=row['n'];k=row['selection']['selected']
        assert digest(p)==h and row['steps']==30000 and row['batch']==1024
        assert digest(p.with_suffix('.csv'))==row['trajectory']
        pack=D/'models'/f'{tag}.npz'
        assert digest(pack)==row['model']
        ref=js(RGB/'models'/f'{tag}_dc.json')
        assert ref['feature_sha']==row['feature'] and ref['train']==row['train']
        assert row['base']==ref['results']['D19']['ply_sha'] and ref['payload_sha']==row['D19_delta']
        assert row['mass_error']<1.e-6
        with np.load(pack) as b:
            assert len(b['ids'])==k==len(np.unique(b['ids']))
            assert 0<=b['ids'].min()<=b['ids'].max()<n and b['axis'].max()<2
            assert k<=n//48 and k<=row['selection']['eligible']
            assert b['Fixed20'].shape==(n,4) and b['Dense20'].shape==(n+k,4)
            assert b['Dense20'].dtype==b['Fixed20'].dtype==np.int8
            armchange=[np.count_nonzero(b[a]) for a in ['Fixed20','Dense20']]
        measures=read(p.with_suffix('.csv'))
        assert np.isfinite(measures.select_dtypes('number').values).all()
        assert len(measures)==602
        starts=600+100*(np.arange(k)*144//k)
        assert np.unique(starts).tolist()==plan['range']
        for arm,events in measures.groupby('arm'):
            assert events.step.tolist()==[1]+list(range(100,30001,100))
            expected=n+np.searchsorted(starts,events.step,side='right')*int(arm=='Dense20')
            assert np.array_equal(expected,events.n)
        assert len(row['states'])==14
        assert all(a['mae']<.0005 for a in row['initial']+row['final'])
        run.append(dict(scene=row['scene'],teacher=row['teacher'],steps=row['steps'],n=n,splits=k,n_out=n+k,
                       train_views=len(row['train']),rays=row['rays'],paths=row['paths'],mass_error=row['mass_error'],
                       fixed_updates=armchange[0],dense_updates=armchange[1],
                       trace_initial=max(a['mae']for a in row['initial']),trace_final=max(a['mae']for a in row['final']),
                       trace_max_error=max(a['max']for a in row['final']),duration=row['duration'],reserved_mib=row['peak_reserved_mib']))
        if not live:continue
        lp=D/'live'/f'{tag}.json'
        assert digest(lp)==close[tag]
        meta=js(lp)
        assert meta['source']==row['model'] and meta['steps']==300
        assert digest(lp.with_suffix('.npz'))==meta['model'] and digest(lp.with_suffix('.csv'))==meta['trajectory']
        traj=read(lp.with_suffix('.csv'))
        assert len(traj)==600 and np.isfinite(traj.select_dtypes('number').values).all()
        for a,stat in enumerate(meta['stats']):
            assert stat['arm']==lplan['arms'][a] and stat['active']==k*(a+1)
            assert stat['n']==n+a*k
            pth=traj[traj.arm==stat['arm']]
            assert pth.step.tolist()==list(range(1,301)) and pth.view.tolist()==meta['order']
            assert set(pth.view)==set(ref['train'])
            with np.load(lp.with_suffix('.npz')) as b:
                x=b[stat['arm']]
                assert x.shape==(stat['active'],13) and np.isfinite(x).all()
                assert hashlib.sha256(x.tobytes()).hexdigest()==stat['final']
            geo.append(dict(scene=row['scene'],teacher=row['teacher'],**stat,reserved_mib=meta['reserved_mib']))
    run=pd.DataFrame(run)
    write("runs.csv",run,save,['scene','teacher'])
    print('Paired fields, input points, splits, steps:',len(run),run.n.sum(),run.splits.sum(),2*run.steps.sum())
    if live:
        print('Full-frame local continuations:',len(geo)*300)
        write('geometry.csv',pd.DataFrame(geo),save,['scene','teacher','arm'])
    return run

def frame_summary(save,geo,run):
    tables=['base']+(['geo'] if geo else [])
    raw=[];details=[]
    for scope in tables:
        expected=pd.concat([read(path)for path in sorted((D/'held').glob(f'*_{scope}.csv'))],ignore_index=True)
        view=read(D/f'{scope}_frames.csv')
        keys=['scene','teacher','stage','view','split']
        pd.testing.assert_frame_equal(view.sort_values(keys).reset_index(drop=True),expected.sort_values(keys).reset_index(drop=True),check_dtype=False)
        for tag in JOBS:
            info=js(D/'held'/f'{tag}_held_{scope}.json')
            details.extend(info)
        raw.append(view)
    allframes=pd.concat(raw,ignore_index=True)
    assert not allframes.duplicated(['stage','scene','teacher','view']).any()
    fields=pd.DataFrame(details)
    assert (fields.parents==fields.merge(run,how='left',on=['scene','teacher']).n).all()
    for (sc,t),q in fields.groupby(['scene','teacher']):
        sizes=run[(run.scene==sc)&(run.teacher==t)].iloc[0]
        for name in ['D19','Fixed20']+(['GeoFixed20']if geo else []):
            r=q[q.stage==name].iloc[0]
            assert r.points==sizes.n and r.feature==js(D/'metrics'/f'{sc}_{t}.json')['feature']
        for name in ['Static20','Dense20']+(['GeoDense20','Prune20']if geo else []):
            r=q[q.stage==name].iloc[0]
            assert r.points==sizes.n_out
        sel=q.set_index('stage')
        for col in ['xyz','rotation','scale','base_ids','feature']:
            assert sel.loc['Static20',col]==sel.loc['Dense20',col]
            assert sel.loc['D19',col]==sel.loc['Fixed20',col]
        if geo:
            for after,before in [('GeoFixed20','Fixed20'),('GeoDense20','Dense20')]:
                assert sel.loc[after,'feature']==sel.loc[before,'feature']
                assert sel.loc[after,'base_ids']==sel.loc[before,'base_ids']
                for col in ['xyz','rotation','scale']:
                    assert sel.loc[after,col]!=sel.loc[before,col]
    assert len(fields)==32*(7 if geo else 4)
    for name,g in allframes.groupby(['stage','teacher']):
        stage=name[0]
        held=g[g.split=='held'];train=g[g.split!='held']
        assert len(held)==43 and held.cosine.count()==18
        assert len(train)==(0 if '+' in stage else 24)
        assert all(held.grid.notna()==held.cosine.notna())
        assert len(set(zip(held.scene,held.view))&set(zip(train.scene,train.view)))==0
        for scene,q in held.groupby('scene'):
            key=scene+'_'+name[1]
            assert not set(q.view)&set(js(D/'metrics'/f'{key}.json')['train'])
    use=['D19','Static20','Fixed20','Dense20','D19+R19']
    assert set(allframes.stage)==set(FULL if geo else use)
    assert np.isfinite(allframes[METRICS[:-1]]).all().all()
    ag=lambda a,b:a.groupby(b,sort=True)[METRICS].mean().reset_index()
    by_field=ag(allframes,['split','scene','teacher','stage'])
    by_scene=ag(by_field,['split','scene','stage'])
    by_teacher=ag(by_field,['split','teacher','stage'])
    totals=ag(by_scene,['split','stage'])
    for key,a in [('by_field',by_field),('by_scene',by_scene),('by_teacher',by_teacher),('mean',totals)]:
        if geo:write(key+'.csv',a,save)
    contrasts=[('Dense20','Fixed20'),('Dense20','D19'),('Fixed20','D19'),('Static20','D19'),('Dense20','Static20')]
    if geo:contrasts.extend([('GeoDense20','GeoFixed20'),('GeoDense20','Dense20'),('GeoFixed20','Fixed20'),
                             ('GeoDense20','D19'),('Prune20','GeoDense20'),('GeoDense20+R19','D19+R19'),
                             ('GeoDense20+R19','GeoFixed20+R19'),('GeoDense20+R19','GeoDense20')])
    pairs=[]
    for split in ['held','train_sample']:
        a=by_scene[by_scene.split==split]
        fields=by_field[by_field.split==split]
        for trial,control in contrasts:
            if trial not in a.stage.unique():continue
            for key in METRICS:
                diff=a.pivot(index='scene',columns='stage',values=key)
                delta=(diff[trial]-diff[control]).dropna()
                if len(delta)==0:continue
                assert len(delta)==8
                rng=np.random.default_rng(2640)
                boot=rng.choice(delta.to_numpy(),(20000,8)).mean(1)
                lo,hi=np.quantile(boot,[.025,.975])
                env=delta.rename(index={'lounge':'room'}).groupby(level=0).mean()
                mat=fields.pivot(index=['scene','teacher'],columns='stage',values=key)
                d=mat[trial]-mat[control]
                pairs.append(dict(split=split,trial=trial,control=control,metric=key,mean=delta.mean(),
                    lo=lo,hi=hi,groups7=env.mean(),positive=int((delta>0).sum()),field_positive=int((d>0).sum()),
                    min_scene=delta.idxmin(),min=delta.min(),max_scene=delta.idxmax(),max=delta.max()))
    pairs=pd.DataFrame(pairs)
    if geo:write('paired.csv',pairs,save)
    print('frames',len(allframes))
    print(totals.to_string(index=False))
    print(pairs[(pairs.split=='held')&(pairs.metric=='psnr')].to_string(index=False))

if __name__=='__main__':
    full='--base' not in sys.argv
    save='--save' in sys.argv
    run=check_train(save,full)
    if '--training' not in sys.argv:frame_summary(save,full,run)
