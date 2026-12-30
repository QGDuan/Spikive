"""Paired estimates with equal teacher and scene weights; an additional environment analysis merges room and lounge."""
from pack18 import *
import scale_pack as sp
from itertools import product
M=BASE/'metrics'
D=sp.ROOT/'metrics'
PHOTO=['psnr','ssim','mae','edge_mae']
NEG={'mae','edge_mae'}
OLD_ARMS=['U14','U16','Xjoint','R17']

def keys():
    return product(SCENES,FIELDS)
def extract(is_scale):
    path=D if is_scale else M
    rows=[];train=[];report=[]
    metrics=PHOTO+['alpha','coverage']+(['purity','valid_mass'] if is_scale else [])
    if is_scale:
        sp.scale_lock()
        arms=['R18']+list(sp.INTERVENTIONS)
        source=[x for x in read(M/'views.csv')if x['stage']=='R18']
        stage='R18'
    else:
        check_lock()
        arms=OLD_ARMS+list(ARMS)
        source=[x for x in read(OLD/'metrics/views.csv')if x['stage'] in OLD_ARMS]
        stage='R17'
    prior={(x['scene'],x['teacher'],int(x['view'])):x for x in source if x['stage']==stage}
    reviews=[]
    for s,t in keys():
        tag=job(s,t);r=meta(path.parent/'models'/tag)
        _,_,trainset,held,teachers,_=cameras(s)
        assert r['train']==(teachers if is_scale else trainset)
        assert not set(r['train'])&set(held)
        fields=dict(scene=s,teacher=t,n=r['n'],train_views=len(r['train']),held_views=len(held),seconds=r['seconds'],bytes=r['bytes'])
        if is_scale:
            j=r['details']
            train.append(dict(**fields,peak_mib=r['peak_mib'],nonzero=j['nonzero'],conflict=j['conflict'],min_aligned_dot=j['min_aligned_dot'],
                expand=j['n_expand'],contract=j['n_contract'],missing=j['missing_vectors'],
                **{f'{arm}_rms':v for arm,v in zip(sp.STORED,j['step_rms'])},
                **{f'{arm}_max':v for arm,v in zip(sp.STORED,j['step_max'])}))
            for name in ('pure','rgb'):
                fd=j['finite_diff'][name]
                reviews.append(dict(scene=s,teacher=t,view=r['train'][0],metric=name,**fd,ratio=fd['secant']/fd['gradient']))
        else:
            train.append(dict(**fields,peak_mib=r['gpu_reserved_mib'],**r['checks'],affected=r['n_touched'],
                      changed_DC=r['results']['R18']['changed_DC'],rms=r['results']['R18']['rms'],max_abs=r['results']['R18']['max_abs'],
                      rgb_residual=r['rgb_residual'][-1],h1_residual=r['h1_residual'][-1]))
        local=read(path/f'{tag}.csv')
        if not is_scale:local+=[x for x in source if x['scene']==s and x['teacher']==t and x['stage']!='R17']
        for x in local:
            v=int(x['view']);a=x['stage'].replace('_repeat','')
            assert v in held and a in arms
            rows.append(dict(scene=s,teacher=t,view=v,stage=a,points=int(x['points']),**{k:float(x[k])for k in metrics}))
            if a==stage:
                report.append(dict(scene=s,teacher=t,view=v,**{k:float(x[k])-float(prior[s,t,v][k]) for k in PHOTO+['alpha','coverage']}))
    assert len(rows)==len({(x['scene'],x['teacher'],x['view'],x['stage'])for x in rows})==172*len(arms)
    assert len(report)==172
    dump(path/'views.csv',rows);dump(path/'fits.csv',train);dump(path/'repeat.csv',report)
    if reviews:dump(path/'gradient.csv',reviews)
    results=dict(views=43,fields=32,images_per_arm=172,
        peak_mib=max(x['peak_mib']for x in train),fit_seconds=sum(x['seconds']for x in train),bytes=sum(x['bytes']for x in train),points=sum(x['n']for x in train),
        max_abs_baseline_error={k:max(abs(x[k])for x in report)for k in PHOTO+['alpha','coverage']})
    if is_scale:
        results.update(nonzero=sum(x['nonzero']for x in train),conflict=sum(x['conflict']for x in train),min_aligned_dot=min(x['min_aligned_dot']for x in train),
                       expand=sum(x['expand']for x in train),contract=sum(x['contract']for x in train),missing=sum(x['missing']for x in train))
        for arm in ('pure','rgb'):
            values=[x['ratio']for x in reviews if x['metric']==arm]
            results[arm]=dict(same_sign=int((np.asarray(values)>0).sum()),median_secant_over_gradient=float(np.median(values)),range=[min(values),max(values)])
    else:
        audit=read(M/'export_audit.csv')
        results.update(exports=len(audit),frozen=all(r['invariant']=='True' and r['from_export']=='True'for r in audit),nnz=sum(x['nnz']for x in train),
            affected=sum(x['affected']for x in train),changed_DC=sum(x['changed_DC']for x in train),
            **{k:max(x[k]for x in train)for k in ('projection','transpose','rgb_original','max_abs')})
    (path/'audit.json').write_text(json.dumps(results,indent=1))
    print(json.dumps(results,indent=1))
    return rows,metrics,arms,path

def mean(rows,metrics):
    assert rows
    return {k:np.mean([r[k]for r in rows]) for k in metrics}
def summarize(is_scale):
    rows,metrics,arms,path=extract(is_scale)
    def group(rs,by):
        bags={}
        for row in rs:
            tags=tuple(row[k]for k in by)
            bags.setdefault(tags,[]).append(row)
        return [dict(zip(by,tags),**mean(v,metrics))for tags,v in bags.items()]
    fields=group(rows,['scene','teacher','stage'])
    cams=group(rows,['scene','view','stage'])
    teachers=group(fields,['teacher','stage'])
    scenes=group(fields,['scene','stage'])
    overall=[dict(scene='mean',**x)for x in group(scenes,['stage'])]
    for tab,name in ((fields,'fields'),(cams,'cameras'),(teachers,'teachers'),(scenes+overall,'summary')):
        dump(path/f'{name}.csv',tab)
    rng=np.random.default_rng(18881)
    simple=rng.integers(8,size=(30000,8))
    grouped=rng.integers(7,size=(30000,7))
    pairs=([(a,'R18')for a in arms[1:]]+[('joint','rgb'),('pure','reverse')] if is_scale else
           [('R18',a)for a in arms if a!='R18']+[(a,'R17')for a in ('S18','P18')])
    deltas=[];individual=[];envs=[]
    for arm,ref in pairs:
        for k in metrics:
            sign=-1 if k in NEG else 1
            def diff(rows):
                def col(a):return np.array([x[k] for x in rows if x['stage']==a])
                return col(arm)-col(ref)
            assert [x['scene']for x in scenes if x['stage']==arm]==SCENES
            e=diff(scenes);lo,hi=np.quantile(e[simple].mean(1),[.025,.975])
            take=np.array([s not in ('room','lounge')for s in SCENES])
            env=np.r_[e[take],e[~take].mean()]
            a,b=np.quantile(env[grouped].mean(1),[.025,.975])
            sig=dict(arm=arm,reference=ref,metric=k)
            deltas.append(dict(**sig,difference=e.mean(),ci_low=lo,ci_high=hi,scenes_better=int((e*sign>0).sum()),
                               teachers_better=int((sign*diff(teachers)>0).sum()),scene_teachers_better=int((sign*diff(fields)>0).sum()),
                               views_better=int((sign*diff(cams)>0).sum()),min_scene=SCENES[np.argmin(e)],min_scene_delta=e.min(),
                               max_scene=SCENES[np.argmax(e)],max_scene_delta=e.max(),exclude_largest_abs=np.delete(e,np.argmax(abs(e))).mean()))
            envs.append(dict(**sig,mean_seven_environments=env.mean(),ci_low=a,ci_high=b,exclude_both_room_and_lounge=e[take].mean()))
            individual.extend(dict(scene=s,**sig,difference=v)for s,v in zip(SCENES,e))
    dump(path/'deltas.csv',deltas);dump(path/'scene_deltas.csv',individual);dump(path/'environments.csv',envs)
    for row in overall:print(row)
    for row in deltas:
        if (row['reference'] in ('R17','R18','rgb') and row['metric']=='psnr') or (row['arm']=='R18' and row['reference']=='R17'):
            print(row)
if __name__=='__main__':
    summarize('--scale' in sys.argv)
