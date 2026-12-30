"""Aggregate exact view-paired and equal-scene summaries. Never choose a scene-specific model."""
from pathlib import Path
from collections import defaultdict
import math,sys
from statistics import mean
import numpy as np
import render9_pack
from render9_pack import ROOT,base
metric=ROOT/'metrics'
operands=('orig','conditional','rawlocal','direction','trust')
fields=('psnr','ssim','mae','coverage','edge_f1')
def avg(a):return {k:mean(float(r[k])for r in a)for k in fields}
def rows(mode,name):
    files=[ROOT/f'render/{sc}/{mode}_{name}.csv'for sc in base.SCENES]
    if not all(f.exists()for f in files):return []
    r=[x for f in files for x in base.read_csv(f)]
    assert {x['scene']for x in r}==set(base.SCENES)
    assert len(r)==43 and sum(int(x['click'])for x in r)==18
    return r
def write(name,x):
    if x:base.write_csv(metric/f'render9_{name}.csv',x)
def summary():
    views=[];report=[];replay=[];diag=[];proof=[]
    v8=base.read_csv(ROOT.parent/'gsn-split/metrics/multi8_views.csv')
    old={(x['scene'],x['method'],x['view']):x for x in v8}
    groups=defaultdict(list)
    for mode in operands:
        for name in base.ARMS:
            a=rows(mode,name)
            if not a:continue
            assert all(x['method']==mode+'_'+name for x in a)
            for x in a:
                k=x['scene'],x['view']
                baseline=old[k[0],'rgb',k[1]]
                assert all(x[z]==baseline[z]for z in ('steps','train','test','seed_order','click'))
                if mode=='orig':
                    before=old[k[0],name,k[1]]
                    assert before['feature_sha']==x['feature_sha']
                    replay.append(dict(scene=k[0],teacher=name,view=k[1],delta=float(x['psnr'])-float(before['psnr']),same_alpha=int(before['alpha_sha']==x['alpha_sha'])))
                groups[mode,name,x['scene']].append(x)
            views.extend(a)
            if name!='rgb':
                for sc in base.SCENES:
                    d=base.read_csv(ROOT/f'render/{sc}/{mode}_{name}_stats.csv')
                    assert len(d)==45 and len(set(x['view']for x in d))==15
                    for x in d:
                        assert all(math.isfinite(float(v))for k,v in x.items()if k not in ('scene','method','param'))
                    diag+=d
    assert len({(x['scene'],x['start'])for x in views})==8
    assert len({(x['scene'],x['view'])for x in views})==43
    for (mode,name,sc),a in groups.items():
        assert len({x['feature_sha']for x in a})==1
        base_m='trust'if mode in ('rawlocal','direction')else ('orig'if mode=='conditional'else mode)
        if not groups.get((base_m,'rgb',sc)):continue
        r=groups[base_m,'rgb',sc]
        assert [x['view']for x in a]==[x['view']for x in r]
        ref=avg(r)
        obs=avg(a)
        prior=avg(groups['orig',name,sc])
        vals=dict(**obs,**{f'd_{k}_rgb':obs[k]-ref[k]for k in fields},**{f'd_{k}_v8':obs[k]-prior[k]for k in fields})
        report.append(dict(scene=sc,mode=mode,teacher=name,n=len(a),base=base_m,**vals))
        proof.append(dict(scene=sc,mode=mode,teacher=name,feature_sha=a[0]['feature_sha'],train_views=int(a[0]['train']),eval_views=len(a),ram=max(float(x['peak_mb'])for x in a)))
    overall=[]
    for mode in operands:
        for name in (*base.ARMS,'four'):
            a=[q for q in report if q['mode']==mode and (q['teacher']==name or (name=='four'and q['teacher']!='rgb'))]
            if not a or (name=='four'and len(a)!=32):continue
            assert len(a)in(8,32)
            vals={k:mean(q[k]for q in a)for k in list(a[0])[5:]}
            overall.append(dict(mode=mode,teacher=name,n=sum(q['n']for q in a),base=a[0]['base'],wins_psnr=sum(q['d_psnr_rgb']>0 for q in a),wins_ssim=sum(q['d_ssim_rgb']>0 for q in a),**vals))
            print(mode,name,'%.6f %.7f dRGB %.6f dV8 %.6f'%(vals['psnr'],vals['ssim'],vals['d_psnr_rgb'],vals['d_psnr_v8']))
    stats=[]
    for mode in operands:
        for name in (*base.ARMS[1:],'four'):
            subset=[x for x in diag if x['method'].startswith(mode+'_')and(name=='four' or x['method'].endswith('_'+name))]
            if not subset or (name=='four' and len(subset)!=1440):continue
            for sc in ('eight',*base.SCENES):
                d=[x for x in subset if sc=='eight'or sc==x['scene']]
                s=lambda k:sum(float(y[k])for y in d)
                def ratio(k,j):return s(k)/s(j)if j in d[0]and k in d[0]and s(j)>0 else ''
                bad=s('adam_bad')/(s('adam_bad')+s('adam_good'))if 'adam_bad'in d[0]else ''
                stats.append(dict(mode=mode,teacher=name,scene=sc,frame_groups=len(d)//3,active=int(s('active')),
                    raw_conflict=ratio('oppose','active'),after_projection=ratio('project_oppose','active'),
                    adam_conflict=ratio('adam_oppose','active'),adam_abs_bad=bad,
                    accepted=ratio('accepted','active'),adverse=ratio('opposed','accepted'),step_ratio=(math.sqrt(ratio('step_norm2','base_norm2'))if 'accepted'in d[0]else ''),
                    mass_high=ratio('saturated','alpha'),mass_low=ratio('zero','alpha'),mass_translucent=ratio('low_alpha','alpha'),
                    d_given_hit=ratio('fgt','alpha'),c_given_hit=ratio('fcf','alpha')))
    for k,r in (('views',views),('scenes',report),('summary',overall),('gradient',stats),('replay',replay),('freeze',proof)):write(k,r)
    if replay:print('max replay delta',max(abs(x['delta'])for x in replay),'same alpha',sum(x['same_alpha']for x in replay),len(replay))
    if proof:print('train views',sum(q['train_views']for q in proof if q['mode']=='orig'and q['teacher']=='rgb'),'peak MiB',max(q['ram']for q in proof))
if __name__=='__main__':summary()
