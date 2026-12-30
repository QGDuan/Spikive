"""Per-ray-camera paired effects and scene-cluster summaries. All endpoints stay in the table."""
from pathlib import Path
import pandas as pd
import numpy as np
import hashlib,json,sys
from seal23 import seal,digest,J,MODES
ARMS=('D19','Geo22','Prior22','Frozen23','Self23','Mean23','Native23','Head23')
T=J/'tables';T.mkdir(exist_ok=True)
def publish(data,name):
    data.to_csv(T/name,index=False,encoding='utf-8-sig',float_format='%.12g')
def parse(mode):
    stamp=seal(mode)
    results=[];tv=[];info=[]
    for p in sorted((J/'measure'/mode).glob('*.json')):
        t=json.loads(p.read_text())
        f=p.with_suffix('.csv');g=p.with_suffix('.tv.csv')
        assert t['lock']==stamp and t['measure']==digest(f)and t['tv']==digest(g)
        z=pd.read_csv(f);q=pd.read_csv(g)
        assert len(z)==t['rows'] and len(q)==t['held'] and len(z)==len(ARMS)*(t['train']+t['held'])
        assert list(z.arm.unique())==list(ARMS)and z['mode'].eq(mode).all()
        assert not z.duplicated(['view','arm']).any()and not q.duplicated(['view']).any()
        assert set(z.loc[z.split.eq('held'),'view'])==set(q.view)
        assert (z.groupby(['view']).split.nunique()==1).all()
        assert np.allclose(z.psnr,-10*np.log10(z.mse),rtol=0,atol=1.e-5)
        assert np.abs(z.mse-z.base_mse-z.power+z.alignment).max()<1.e-12
        assert (q.tv_uid>=q.tv48-2.e-5).all()and(q.tv48>=q.alpha_abs-2.e-5).all()
        assert (q[['rgb_error','alpha_error','tag_error','conservation']].max()<2.e-5).all()
        for branch in ['Geo22','Frozen23']:
            opts={'Geo22':['Geo22','Prior22'],'Frozen23':['Frozen23','Self23','Mean23','Native23','Head23']}[branch]
            assert z.loc[z.arm.isin(opts)].groupby('view')[['alpha','coverage','zero']].nunique().eq(1).all().all()
        assert t['history_error']<1.e-5
        ref=z.pivot(index='view',columns='arm',values='psnr')
        z['dc_change']=z.psnr-[ref.loc[v,r]for v,r in zip(z.view,z.reference)]
        for base in ['D19','Prior22','Frozen23','Self23','Mean23','Native23']:
            z['d_'+base]=z.psnr-z.view.map(ref[base])
        z['rel_mse']=z.mse/z.base_mse-1
        z['improved']=(z.mse<z.base_mse).astype(int)
        z['worse']=(z.mse>z.base_mse).astype(int)
        z['equal']=(z.mse==z.base_mse).astype(int)
        assert np.max(np.abs(z.dc_change+10*np.log10(z.mse/z.base_mse)))<2.e-5
        score=z.loc[(z.split!='held')&z.arm.isin(['Self23','Mean23','Native23'])]
        assert score.groupby(['split','arm']).rel_mse.mean().max()<1.e-7
        results.append(z);tv.append(q)
        info.append({**{k:v for k,v in t.items()if k!='support'},**t['support']})
    full=pd.concat(results,ignore_index=True)
    pts=pd.concat(tv,ignore_index=True)
    counts=full.groupby(['split','arm']).size().unstack()
    assert counts.eq(counts.iloc[:,0],axis=0).all().all()
    assert len(results)==(32 if mode=='FrozenShort'else 2)
    assert len(pts)==(172 if mode=='FrozenShort'else 12)
    assert len(full)==len(ARMS)*(1124 if mode=='FrozenShort'else 88)
    return full,pts,pd.DataFrame(info)
def mean(q,keys,counts=True):
    cols='psnr ssim mae edge_mae alpha coverage zero power alignment base_mse mse dc_change rel_mse'.split()
    cols+=[c for c in q if c.startswith('d_')]
    z=q.groupby(keys+['arm','reference'],sort=False)
    y=z[cols].mean()
    if counts:
        y[['improved','worse','equal']]=z[['improved','worse','equal']].sum()
        y['n']=z.size()
        y['min_change']=z.dc_change.min()
        y['max_change']=z.dc_change.max()
    return y.reset_index()
def confidence(z):
    fields=mean(z,['scene','teacher'])
    rng=np.random.default_rng(2312)
    use=[('Geo22','D19'),('Prior22','Geo22'),('Frozen23','D19'),('Native23','Frozen23'),('Self23','Frozen23'),
         ('Mean23','Frozen23'),('Native23','Self23'),('Native23','Mean23'),
         ('Native23','Prior22'),('Native23','D19'),('Head23','Native23'),('Head23','D19')]
    rows=[]
    # Cluster by scene, treating all four routes and all cameras as repeated observations.
    draws=rng.integers(0,8,size=(20000,8))
    for metric in ['psnr','ssim','mae','edge_mae']:
        wide=fields.pivot(index=['scene','teacher'],columns='arm',values=metric)
        for a,b in use:
            delta=wide[a]-wide[b]
            scene=delta.groupby(level=0).mean().sort_index()
            assert len(scene)==8
            c=scene.to_numpy()[draws].mean(1)
            lo,hi=np.quantile(c,[.025,.975])
            better=-1 if 'mae'in metric else 1
            rows.append(dict(metric=metric,candidate=a,baseline=b,change=scene.mean(),p025=lo,p975=hi,
                improved_fields=(better*delta>0).sum(),improved_scenes=(better*scene>0).sum(),
                worst_scene=(better*scene).idxmin(),worst_scene_change=scene[(better*scene).idxmin()]))
    return pd.DataFrame(rows)
def summarize(modes):
    outputs=[parse(k) for k in modes]
    frames,points,records=(pd.concat([o[j] for o in outputs],ignore_index=True)for j in range(3))
    held=frames[frames.split=='held']
    fields=mean(held,['mode','scene','teacher'])
    equal=mean(fields,['mode'],False)
    scenes=mean(fields,['mode','scene'],False)
    teacher=mean(fields,['mode','teacher'],False)
    pooled=mean(frames,['mode','split'])
    diag=mean(frames,['mode','scene','teacher','split'])
    signals=frames.loc[frames.arm.isin(['Prior22','Native23','Mean23','Self23','Head23']),
           ['mode','scene','teacher','split','view','arm','reference','dc_change','power','alignment','rel_mse']]
    worst=signals.loc[signals.groupby(['mode','split','arm']).dc_change.idxmin()].reset_index(drop=True)
    opt='tv_uid tv48 alpha_abs old_tv_uid feature_relative old_feature_relative visible_uid_recall old_visible_uid_recall shared_mass above_1pct above_10pct p95'.split()
    grouped=points.groupby(['mode','scene','teacher'])[opt].mean().reset_index()
    uncertainty=confidence(held[held['mode']=='FrozenShort'])if'FrozenShort'in modes else None
    outputs={'held_fields.csv':fields,'held_macro.csv':equal,'held_scenes.csv':scenes,'held_teachers.csv':teacher,
        'by_group.csv':pooled,'per_field_by_group.csv':diag,'worst.csv':worst,'optics.csv':grouped,'verification.csv':records}
    if uncertainty is not None:outputs['scene_bootstrap.csv']=uncertainty
    if len(modes)==3:
        for name,data in outputs.items():publish(data,name)
    print(equal[['mode','arm','psnr','ssim','d_D19','d_Prior22','dc_change']].to_string(index=False))
    print(pooled.loc[pooled.arm.isin(['Prior22','Native23','Self23','Mean23']),
             ['mode','split','arm','n','improved','worse','equal','dc_change','rel_mse']].to_string(index=False))
    print('max historical error',records.history_error.max(),'mse identity',frames.residual.max())
    return outputs
if __name__=='__main__':summarize(sys.argv[1:]or MODES)

