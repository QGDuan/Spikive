"""Paired rendering tables. Average views within each scene and teacher before averaging scenes."""
from data15 import *
import itertools
BASE=Z
Z=Path(__file__).resolve().parent
M=Z/'metrics'
METRICS=['psnr','ssim','mae','edge_mae','alpha','coverage']
STAGES=['U14','X15','D15','LegacySplit','Split16','Clip16','Xraw16','X16','Raw16','U16']
PAIRS=[('U14','U16'),('D15','U16'),('X16','U16'),('U14','X16'),('Xraw16','X16'),
       ('Raw16','U16'),('U14','LegacySplit'),('LegacySplit','Split16'),('U14','Split16'),
       ('Split16','Clip16'),('Split16','U16'),('X15','D15'),('X15','X16')]
COLS=['points']+[f'{p}_{k}'for p in ('hold','train')for k in METRICS]
def mean(rows,k):
    assert rows
    return float(np.mean([float(x[k])for x in rows]))
def combine(rows,keys,cols):
    by={}
    for row in rows:
        key=tuple(row[k]for k in keys)
        by.setdefault(key,[]).append(row)
    return [dict(**dict(zip(keys,key)),**{k:mean(group,k)for k in cols})for key,group in by.items()]
def summarize():
    imgs=[];groups=[];info=[];contrib=[];digest=[]
    for sc in SCENES:
        for t in FIELDS:
            tag=job(sc,t)
            rows=read(M/f'{tag}_rerender.csv')+[r for r in read(M/f'{tag}_rgb.csv')if r['stage']=='Raw16']
            rows+=read(M/f'{tag}_fixed.csv')+[r for r in read(BASE/f'metrics/{tag}_rgb.csv')if r['stage']=='X15']
            u=json.loads((M/f'{tag}_train.json').read_text());control=json.loads((M/f'{tag}_fixed.json').read_text())
            assert all((z['scene'],z['teacher'])==(sc,t)for z in rows)
            assert set(r['stage']for r in rows)==set(STAGES)
            assert len(rows)==len(STAGES)*(len(u['held'])+len(u['train']))
            for stage in STAGES:
                stage_rows=[z for z in rows if z['stage']==stage]
                entry=dict(scene=sc,teacher=t,stage=stage,points=int(stage_rows[0]['points']))
                for s in ('hold','train'):
                    items=[z for z in stage_rows if z['split']==s]
                    assert sorted(int(z['view'])for z in items)==u['held'if s=='hold'else 'train']
                    entry.update({s+'_'+k:mean(items,k)for k in METRICS})
                groups.append(entry)
            imgs.extend(rows);c=read(M/f'{tag}_contribution.csv');contrib.extend(c)
            rec=u['splits'][0]
            info.append(dict(scene=sc,teacher=t,**rec,
                **{k:mean(c,k)for k in ('child_fraction','sibling_fraction','visible_over_1_255','visible_over_005','visible_over_010')},
                mean_update=u['validation']['mean'],mean_update_no_split=control['validation']['mean'],
                reserved_mib=u['peak_reserved_mib'],fit_sec=u['seconds'],fixed_sec=control['seconds']))
            digest.append(dict(scene=sc,teacher=t,source=u['source']['ply_sha'],**{k:u['result'][k]for k in ('n','ply_sha','parent_sha','feature_sha','geometry_sha')}))
    assert len([r for r in imgs if r['split']=='hold'])==43*4*len(STAGES)
    scenes=combine(groups,['scene','stage'],COLS)
    teachers=combine(groups,['teacher','stage'],COLS)
    macro=combine(scenes,['stage'],COLS)
    cameras_rows=[]
    for sc in SCENES:
        for v in sorted(set(int(r['view'])for r in imgs if r['scene']==sc and r['split']=='hold')):
            camera=dict(scene=sc,view=v)
            for stage in ('U14','D15','X16','U16'):
                items=[r for r in imgs if r['scene']==sc and int(r['view'])==v and r['stage']==stage and r['split']=='hold']
                assert len(items)==len(FIELDS)
                for k in ('psnr','ssim'):
                    camera[stage+'_'+k]=mean(items,k)
            for base in ('U14','D15','X16'):
                for k in ('psnr','ssim'):
                    camera['delta_vs_'+base+'_'+k]=camera['U16_'+k]-camera[base+'_'+k]
            cameras_rows.append(camera)
    assert len(cameras_rows)==43
    dump(M/'camera_pairs.csv',cameras_rows)
    paired=[];overview=[]
    rng=np.random.default_rng(20261223)
    indices=rng.integers(0,len(SCENES),size=(20000,len(SCENES)))
    lookup={(r['scene'],r['stage']):r for r in scenes}
    for a,b in PAIRS:
        part=[dict(scene=sc,base=a,test=b,**{c:lookup[sc,b][c]-lookup[sc,a][c]for c in COLS})for sc in SCENES]
        paired+=part
        for col in ('hold_psnr','hold_ssim','hold_mae','hold_edge_mae','train_psnr','train_ssim'):
            deltas=np.array([p[col]for p in part])
            lower,upper=np.quantile(deltas[indices].mean(1),[.025,.975])
            overview.append(dict(base=a,test=b,metric=col,delta=float(deltas.mean()),positive_scenes=int((deltas>0).sum()),
                     negative_scenes=int((deltas<0).sum()),bootstrap_lo=float(lower),bootstrap_hi=float(upper)))
    for name,items in [('views',imgs),('groups',groups),('scenes',scenes),('teachers',teachers),('macro',macro),
                       ('pairs',paired),('intervals',overview),('splits',info),('contribution',contrib),('digests',digest)]:
        dump(M/(name+'.csv'),items)
    for m in macro:print(m['stage'],*[round(m[k],6)for k in ('hold_psnr','hold_ssim','train_psnr','train_ssim')])
    print('Gaussians',sum(x['n_in']for x in info),sum(x['n_out']for x in info),'children',sum(x['splits']for x in info))
    print('views',len(imgs),'groups',len(groups),'children T.alpha',mean(info,'child_fraction'))
    return groups,scenes,macro,info,overview
if __name__=='__main__':summarize()
