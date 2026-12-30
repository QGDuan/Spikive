"""Independent aggregation. Default reads and verifies existing tables."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from data15 import SCENES,FIELDS,job,sha
from export21 import J,ARMS
V20=J.parents[1]/'gsn-v20/fhgs'
STAGES=('D19',*ARMS)
def output(f,x,save):
    if save:
        x.to_csv(f,index=False,encoding='utf-8-sig')
    else:
        y=pd.read_csv(f)
        pd.testing.assert_frame_equal(x.reset_index(drop=True),y,check_dtype=False,atol=1e-10,rtol=1e-9)

def branches(save):
    lock=json.loads((J/'branches_sealed.json').read_text())
    assert len(lock)==32
    fields=[]
    topo=[]
    old=pd.read_csv(V20/'base_frames.csv')
    old=old[(old.stage=='D19')&(old.split=='held')]
    source=pd.read_csv(V20/'fields_sha.csv')
    source=source[source.variant=='D19']
    for s in SCENES:
        for t in FIELDS:
            name=job(s,t)
            f=J/'models'/name
            raw=f.with_suffix('.json').read_bytes()
            assert sha(raw)==lock[name]
            j=json.loads(raw)
            assert (s,t)==(j['scene'],j['teacher']) and sha(f.with_suffix('.npz').read_bytes())==j['payload_sha']
            assert j['script']==sha((J/'branches21.py').read_bytes())
            ref=source[(source.scene==s)&(source.teacher==t)].iloc[0]
            assert j['base']==ref.ply_sha and j['feature']==ref.feature_sha and j['n_in']==ref.n
            r=j['results']
            assert j['splits']==j['accepted']+j['retracted'] and j['n_out']==j['splits']+j['n_in']
            assert j['removed']==j['retracted']+j['extinct']
            assert r['Pruned21']['live_uids']==j['n_in']-j['extinct']
            assert r['Pruned21']['n']==j['n_out']-j['removed']
            assert r['Identity21']['n']==j['n_in']+j['accepted']
            assert r['Identity21']['live_uids']==j['n_in']
            assert all(r['Identity21'][k]==r['Support21'][k] for k in ('feature_sha','u16_index','parent_sha','n','live_uids'))
            df=pd.read_csv(J/'metrics'/(name+'.csv'))
            o=old[(old.scene==s)&(old.teacher==t)].sort_values('view')
            assert len(j['train'])==15 and set(j['train']).isdisjoint(o.view)
            assert len(df)==4*len(o) and set(df.arm)==set(STAGES) and set(df.scene)=={s} and set(df.teacher)=={t}
            assert np.isfinite(df.iloc[:,3:]).all().all() and df.adjoint_error.max()<5e-5
            for arm,g in df.groupby('arm'):
                assert g.view.tolist()==o.view.tolist()
                if arm=='D19':
                    for k in ('psnr','ssim','alpha','coverage'):
                        assert np.allclose(g[k],o[k],rtol=0,atol=1e-5)
                else:
                    assert set(g.n)=={r[arm]['n']}
            topo.append({k:v for k,v in j.items() if k not in ('train','results','script','payload_sha','feature','base')})
            fields.append(df)
    df=pd.concat(fields,ignore_index=True)
    assert len(df)==688 and not df.duplicated(['scene','teacher','arm','view']).any()
    ancestry=pd.DataFrame(topo)
    output(J/'topology.csv',ancestry,save)
    cols=list(df.columns[4:])
    q=df.groupby(['scene','teacher','arm'])[cols].mean().reset_index()
    q.insert(3,'views',df.groupby(['scene','teacher','arm']).size().values)
    output(J/'by_field.csv',q,save)
    scene=q.groupby(['scene','arm'])[cols].mean().reset_index()
    output(J/'by_scene.csv',scene,save)
    output(J/'by_teacher.csv',q.groupby(['teacher','arm'])[cols].mean().reset_index(),save)
    mean=scene.groupby('arm')[cols].mean().loc[list(STAGES)].reset_index()
    output(J/'mean.csv',mean,save)
    tests=[]
    # Paired resampling across scenes. Each draw includes all four teachers within each sampled scene.
    boot=np.random.default_rng(2640).integers(0,len(SCENES),size=(50000,len(SCENES)))
    for arm,ref in [('Pruned21','D19'),('Identity21','D19'),('Support21','D19'),
                    ('Identity21','Pruned21'),('Support21','Pruned21'),('Support21','Identity21')]:
        for key in ('psnr','ssim','relative_feature_error','visible_recall','shared_mass','mass_l1'):
            v=scene.pivot(index='scene',columns='arm',values=key).loc[SCENES]
            d=(v[arm]-v[ref]).values
            low,high=np.quantile(d[boot].mean(1),[.025,.975])
            tests.append(dict(arm=arm,reference=ref,metric=key,change=d.mean(),lower=low,upper=high,
                       positive=(d>0).sum(),negative=(d<0).sum(),minimum=d.min(),maximum=d.max()))
    output(J/'paired.csv',pd.DataFrame(tests),save)
    print('Matched historical frames per arm',len(df)//4)
    print(mean[['arm','psnr','ssim','relative_feature_error','visible_recall','shared_mass','mass_l1']].to_string(index=False))
    print(ancestry[['n_in','splits','removed','extinct','partial','retracted','accepted']].sum().to_string())
    print(pd.DataFrame(tests).query("metric=='psnr'").to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    branches(a.save)
