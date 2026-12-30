"""Pair on exactly the same camera and teacher. Report all laws, with and without calibration."""
from outer17 import *
from statistics import mean
M=A/'metrics'
SCORE=('psnr','ssim','mae','edge_mae','alpha','coverage','objective')
MAIN=('R17',)+BRANCHES
ALL=MAIN+tuple(k+'_check' for k in BRANCHES)
def average(rs):
    assert rs
    return {k:mean(float(r[k])for r in rs)for k in SCORE}
def gather():
    shots=[];fields=[];models=[];traces=[];paths=[]
    for sc in SCENES:
        *_,train,held,teachers,photos=cameras(sc)
        for t in FIELDS:
            key=job(sc,t);cfg=meta(A/'models'/key);tc=meta(A/'trust'/key)
            assert tc['raw_sha']==cfg['sha'] and set(cfg['fit'])|set(cfg['val'])==set(train)
            assert not set(cfg['fit'])&set(cfg['val']) and not set(held)&set(train)
            assert cfg['val']==tc['check_views']
            assert cfg['r17']==meta(WORK/'models'/key)['results']['R17']['ply_sha']
            paths.append(dict(scene=sc,teacher=t,fit=len(cfg['fit']),val=len(cfg['val']),held=len(held),
                n=cfg['n'],steps=cfg['steps'],order=cfg['order_sha'],source=cfg['r17'],feature=cfg['feature_sha'],
                seconds_fit=cfg['seconds'],seconds_check=tc['seconds'],bytes=cfg['bytes']+tc['bytes'],mib=cfg['gpu_reserved_mib']))
            for k in BRANCHES:
                z=cfg['params'][k];w=tc['coefficients'][k]
                traces.append(dict(scene=sc,teacher=t,stage=k,mean_abs_delta=z['abs_alpha'],max_abs_delta=z['max_alpha'],
                    mean_delta=z['avg_alpha'],weight=w['mean'],positive=w['positive'],calibrated_mean_abs_delta=w['abs_alpha'],
                    raw_sha=z['sha'],calibrated_sha=w['logit_sha']))
            rs=read(M/(key+'_internal.csv'))+read(M/(key+'_outer.csv'))
            shots.extend(rs)
            for part in ('fit','val','hold'):
                vs=held if part=='hold'else cfg[part]
                for stage in ALL if part=='hold'else MAIN:
                    items=[r for r in rs if r['split']==part and r['stage']==stage]
                    assert [int(r['view'])for r in items]==vs
                    fields.append(dict(scene=sc,teacher=t,stage=stage,split=part,**average(items)))
    assert len(shots)==4*(238*5+43*9) and len(paths)==32
    assert len({r['feature']for r in paths})==32 and len({r['source']for r in paths})==32
    dump(M/'fields.csv',fields);dump(M/'trace.csv',traces);dump(M/'protocol.csv',paths)
    return fields,paths,shots
def report(fields,paths,shots):
    sm=[];diff=[];by_t=[];num=[]
    idx=np.random.default_rng(2077).integers(8,size=(30000,8))
    for part in ('fit','val','hold'):
        arms=ALL if part=='hold'else MAIN
        for k in arms:
            rs=[r for r in fields if r['split']==part and r['stage']==k];assert len(rs)==32
            for s in SCENES+['mean']:
                sel=[r for r in rs if r['scene']==s or s=='mean']
                sm.append(dict(scene=s,stage=k,split=part,**average(sel)))
            for t in FIELDS:
                by_t.append(dict(teacher=t,stage=k,split=part,**average([r for r in rs if r['teacher']==t])))
        pairs=[(k,'R17') for k in arms[1:]]+[(k,'logistic')for k in BRANCHES[1:]]
        if part=='hold':
            pairs.extend([(k+'_check',k)for k in BRANCHES])
            pairs.extend([(k+'_check','logistic_check')for k in BRANCHES[1:]])
        for new,old in pairs:
            for metric in SCORE:
                items=lambda k:np.array([x[metric]for x in sm if x['stage']==k and x['split']==part and x['scene']!='mean'])
                z=items(new)-items(old);assert len(z)==8
                ci=np.quantile(z[idx].mean(1),[.025,.975])
                diff.append(dict(stage=new,reference=old,split=part,metric=metric,delta=z.mean(),lo=ci[0],hi=ci[1],
                    scenes_positive=int((z>0).sum()),scenes_negative=int((z<0).sum()),largest_abs=max(abs(z))))
        for head in ('','_check')if part=='hold'else ('',):
            for k in SCORE:
                sel=lambda law: np.array([float(r[k])for r in shots if r['split']==part and r['stage']==law+head])
                zz=sel('logistic')-sel('repeat')
                num.append(dict(split=part,check=bool(head),metric=k,images=len(zz),mean_abs=np.mean(abs(zz)),peak_abs=max(abs(zz))))
    dump(M/'summary.csv',sm);dump(M/'deltas.csv',diff);dump(M/'teachers.csv',by_t);dump(M/'numeric.csv',num)
    stat=dict(training_runs=32*len(BRANCHES),fit_views=sum(r['fit']for r in paths)//4,
        val_views=sum(r['val']for r in paths)//4,held_views=sum(r['held']for r in paths)//4,
        images_per_arm=172,training_seconds_sum=sum(r['seconds_fit']for r in paths),
        calibration_seconds_sum=sum(r['seconds_check']for r in paths),peak_reserved_mib=max(r['mib']for r in paths),
        raw_and_check_bytes=sum(r['bytes']for r in paths),r17_unchanged=True)
    (M/'audit.json').write_text(json.dumps(stat,indent=1))
    print(stat)
    for r in sm:
        if r['scene']=='mean':print(r)
    for r in diff:
        if r['split']=='hold' and r['metric']=='psnr':print(r)
if __name__=='__main__':
    checked();report(*gather())
