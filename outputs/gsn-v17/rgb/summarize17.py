"""Fixed, macro-averaged paired RGB protocol; no pixel, scene or method selection."""
from pack import *
from collections import defaultdict
METRICS='psnr ssim mae edge_mae'.split()
STAGES=['U14','D15','U16','Xjoint','Joint16','C17','N17','R17']
M=BASE/'metrics'
def extract():
    db={}
    for r in read(OLD/'render/metrics/views.csv'):
        if r['split']=='hold' and r['stage'] in STAGES:db[r['scene'],r['teacher'],r['stage'],int(r['view'])]=r
    for s in SCENES:
        for t in FIELDS:
            tag=job(s,t)
            for folder,name in [(OLD/'joint/metrics',tag),(OLD/'joint/metrics',tag+'_fixed'),(M,tag)]:
                for r in read(folder/(name+'.csv')):
                    assert r['scene']==s and r['teacher']==t
                    if r['split']=='hold' and r['stage'] in STAGES:db[s,t,r['stage'],int(r['view'])]=r
    rows=[];shape={};tr=[]
    for s in SCENES:
        root,inputs,train,held,teachers,photos=cameras(s)
        shape[s]=held
        for t in FIELDS:
            info=meta(BASE/'models'/job(s,t))
            assert info['train']==train and set(held).isdisjoint(train)
            e=info['loo_db'];g=info['results']['R17']
            tr.append(dict(scene=s,teacher=t,n=info['n'],train_views=len(train),held_views=len(held),
                loo_joint16=e[0],loo_all_dc=e[1],loo_all_combined=e[2],loo_all_angle=e[3],
                global_dc=info['center'][0][0],global_angular=info['center'][0][1],
                pooled_dc=info['avg'][0],pooled_angular=info['avg'][1],
                leverage=info['mean_leverage'],structural_ratio=info['weight'],
                changed_DC=g['changed_DC'],changed_l1=g['changed_l1'],seconds=info['seconds'],
                gpu_reserved_mib=info['gpu_reserved_mib'],bytes=info['bytes']))
            for v in held:
                for a in STAGES:
                    r=db[s,t,a,v]
                    rows.append(dict(scene=s,teacher=t,view=v,stage=a,points=int(r['points']),
                        **{k:float(r[k])for k in METRICS+['alpha','coverage']}))
    assert sum(map(len,shape.values()))==43 and len(rows)==len(db)==172*len(STAGES)
    assert len(read(M/'export_audit.csv'))==96
    dump(M/'views.csv',rows);dump(M/'fits.csv',tr)
    return rows,shape,tr
def mean(rs,keys=METRICS):
    assert rs
    return {k:float(np.mean([r[k]for r in rs]))for k in keys}
def summarize(rows,shape,tr):
    sm=[];teacher=[];cam=[];by_sc_t=[]
    for s in SCENES:
        for a in STAGES:
            for t in FIELDS:
                rs=[r for r in rows if r['scene']==s and r['stage']==a and r['teacher']==t]
                assert sorted(r['view']for r in rs)==shape[s]
                by_sc_t.append(dict(scene=s,teacher=t,stage=a,**mean(rs)))
            for v in shape[s]:
                rs=[r for r in rows if r['scene']==s and r['stage']==a and r['view']==v]
                assert len(rs)==4
                cam.append(dict(scene=s,view=v,stage=a,**mean(rs)))
            sm.append(dict(scene=s,stage=a,**mean([r for r in by_sc_t if r['scene']==s and r['stage']==a])))
    for a in STAGES:
        sm.append(dict(scene='mean',stage=a,**mean([r for r in sm if r['stage']==a])))
        for t in FIELDS:
            teacher.append(dict(teacher=t,stage=a,**mean([r for r in by_sc_t if r['teacher']==t and r['stage']==a])))
    dump(M/'summary.csv',sm);dump(M/'teachers.csv',teacher);dump(M/'cameras.csv',cam);dump(M/'fields.csv',by_sc_t)
    delta=[];diags=[]
    idx=np.random.default_rng(17731).integers(8,size=(30000,8))
    for a in STAGES[:-1]:
        for k in METRICS:
            def diff(rs):
                new=[r[k] for r in rs if r['stage']=='R17'and r.get('scene')!='mean']
                old=[r[k] for r in rs if r['stage']==a and r.get('scene')!='mean']
                return np.array(new)-np.array(old)
            e=diff(sm);ci=np.percentile(e[idx].mean(1),[2.5,97.5])
            assert len(e)==8
            label=1 if k in ['psnr','ssim']else -1
            delta.append(dict(arm='R17',reference=a,metric=k,difference=float(e.mean()),ci_low=ci[0],ci_high=ci[1],
                scenes_better=int((e*label>0).sum()),teachers_better=int((diff(teacher)*label>0).sum()),
                scene_teachers_better=int((diff(by_sc_t)*label>0).sum()),views_better=int((diff(cam)*label>0).sum()),
                min_scene=SCENES[int(e.argmin())],min_scene_delta=float(e.min()),
                max_scene=SCENES[int(e.argmax())],max_scene_delta=float(e.max()),
                exclude_largest_abs=float(np.delete(e,np.argmax(abs(e))).mean())))
            for s,b in zip(SCENES,e):diags.append(dict(scene=s,arm='R17',reference=a,metric=k,difference=b))
    dump(M/'deltas.csv',delta);dump(M/'scene_deltas.csv',diags)
    audit=read(M/'export_audit.csv')
    stats=dict(views=43,models=32,exports=len(audit),evaluated_images_per_arm=172,
        frozen=all(r['invariant']=='True'for r in audit),
        peak_reserved_mib=max(r['gpu_reserved_mib']for r in tr),
        total_fit_seconds=sum(r['seconds']for r in tr),bytes=sum(r['bytes']for r in tr),
        points=sum(r['n'] for r in tr),changed_l1=sum(r['changed_l1']for r in tr),
        max_abs_repeat_dB=max(float(r['abs_max_repeat_error_db'])for r in audit),
        train_loo_angle_hurts=sum(r['loo_all_angle']<r['loo_joint16']for r in tr),
        train_loo_combined_hurts=sum(r['loo_all_combined']<r['loo_joint16']for r in tr))
    (M/'audit.json').write_text(json.dumps(stats,indent=1))
    print(json.dumps(stats,indent=1))
    for r in sm:
        if r['scene']=='mean':print(r)
    for r in delta:
        if r['metric']=='psnr':print(r)
    return sm,delta
if __name__=='__main__':
    check_lock()
    summarize(*extract())
