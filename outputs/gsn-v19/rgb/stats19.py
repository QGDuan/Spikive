"""Compute paired metrics from rows keyed by scene, field and camera. Never infer a branch from score."""
from eval19 import *
from collections import defaultdict
from itertools import product
M=MET
def unroll():
    files={};z=[]
    def take(p,arms,held=False):
        files[str(p.relative_to(ROOT19.parents[1]))]=sha(p.read_bytes())
        for r in read(p):
            if r['stage'] not in arms or (held and r.get('split')!='hold'):continue
            z.append(dict(scene=r['scene'],teacher=r['teacher'],view=int(r['view']),stage=r['stage'],points=int(r['points']),
                **{k:float(r[k])for k in METRICS}))
    take(prev.OLD/'metrics/views.csv',['U14','U16','Xjoint','Joint16','N17','R17'])
    for s,t in product(SCENES,FIELDS):
        take(ROOT19.parents[1]/f'gsn-v16/joint/metrics/{job(s,t)}_fixed.csv',['Xdc'],True)
    take(M/'measured.csv',['R18',*HEADS,*DC_ARMS])
    arms=list(dict.fromkeys(r['stage']for r in z))
    assert len(arms)==15 and len(z)==172*len(arms)
    expected={(s,t,v)for s,t in product(SCENES,FIELDS)for v in cameras_cached[s][3]}
    for a in arms:
        assert {(r['scene'],r['teacher'],r['view'])for r in z if r['stage']==a}==expected
    (M/'table_inputs.json').write_text(json.dumps(files,indent=1))
    dump(M/'views.csv',z)
    return z
def aggregate(rows,by,keys=METRICS):
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[k]for k in by)].append(row)
    return [dict(zip(by,ix),**{k:float(np.mean([float(r[k])for r in data]))for k in keys}) for ix,data in groups.items()]
def diff(table,a,b,key,labels):
    ix={arm:{tuple(r[k]for k in labels):float(r[key])for r in table if r['stage']==arm}for arm in [a,b]}
    assert ix[a] and ix[a].keys()==ix[b].keys()
    return {i:ix[a][i]-ix[b][i]for i in ix[a]}
def table(rows,path,cold=False):
    fields=aggregate(rows,['scene','teacher','stage'])
    scenes=aggregate(fields,['scene','stage'])
    cameras1=aggregate(rows,['scene','view','stage'])
    teachers=aggregate(fields,['teacher','stage'])
    average=[dict(scene='mean',**a)for a in aggregate(scenes,['stage'])]
    for name,q in [('summary',scenes+average),('fields',fields),('teachers',teachers),('cameras',cameras1)]:
        dump(path/f'{name}.csv',q)
    arms=[x['stage']for x in average]
    pairs=[('R19',i) for i in arms if i!='R19']
    if cold:pairs+=[(a,'V10_8140')for a in ['B19','C19','O19','LeaveOut']]
    else:pairs+=[(a,'R18')for a in ['B19','C19','O19','F19','D19','L19']]+[('D19',i)for i in ['R17','N17','Xdc','Xjoint','F19','L19']]
    rng=np.random.default_rng(190745)
    ix=rng.integers(8,size=(30000,8));ex=rng.integers(7,size=(30000,7))
    deltas=[];env=[]
    for a,b in pairs:
        for key in METRICS[:4]:
            sign=-1 if 'mae' in key else 1
            q=diff(scenes,a,b,key,['scene'])
            xs=np.array([q[(s,)]for s in SCENES]);assert len(xs)==8
            ye=np.r_[[q[(s,)]for s in SCENES if s not in ('room','lounge')],.5*(q['room',]+q['lounge',])]
            low,hi=np.quantile(xs[ix].mean(1),[.025,.975])
            el,eh=np.quantile(ye[ex].mean(1),[.025,.975])
            wins=lambda data,labels:sum(sign*v>0 for v in diff(data,a,b,key,labels).values())
            review=dict(arm=a,reference=b,metric=key)
            deltas.append(dict(**review,difference=xs.mean(),ci_low=low,ci_high=hi,scenes_better=int((sign*xs>0).sum()),
                groups_better=wins(fields,['scene','teacher']),cameras_better=wins(cameras1,['scene','view']),
                images_better=wins(rows,['scene','teacher','view'])))
            env.append(dict(**review,difference=ye.mean(),ci_low=el,ci_high=eh,environments_better=int((ye*sign>0).sum())))
    dump(path/'deltas.csv',deltas);dump(path/'environments.csv',env)
    print(path)
    for v in average:
        print(v['stage'],*[round(v[k],8)for k in METRICS[:4]])
    for v in deltas:
        if v['metric']=='psnr'and v['arm']in ('R19','D19'):print(v)
def diagnostics():
    split=read(T/'metrics/r10_photos.csv')
    assert len(split)==len({r['sha']for r in split})==281
    stats=dict(main_train=sum(r['hold']=='0'for r in split),main_hold=sum(r['hold']=='1'for r in split),
       main_hold_V5visits=sum(r['hold']=='1'and int(r['prior'])>0 for r in split),cold_train=sum(int(r['cold_train'])for r in split),
       cold_hold=sum(int(r['cold_hold'])for r in split),both_held=sum(int(r['hold'])*int(r['cold_hold'])for r in split),
       cold_held_also_primary_train=sum(r['hold']=='0'and r['cold_hold']=='1'for r in split))
    records=[]
    for s,t in product(SCENES,FIELDS):
        d=meta(dcpath(s,t));n=meta(netpath(s,t));photos=cameras_cached[s][5]
        assert d['train']==n['train']==cameras_cached[s][2] and all(photos[i]['hold']=='0'for i in d['train'])
        records.append(dict(scene=s,teacher=t,n=d['n'],train=len(d['train']),held=len(cameras_cached[s][3]),feature_sha=d['feature_sha'],parent_sha=d['parent_sha'],
            dc_seconds=d['seconds'],heads_seconds=n['seconds'],dc_mib=d['peak_reserved_mib'],heads_mib=n['peak_reserved_mib'],
            dc_bytes=d['bytes'],heads_bytes=n['bytes'],head_parameters=n['heads']['R19']['parameters'],**d['checks'],
            **{k:d['results']['D19'][k]for k in ('changed_DC','max_DC','rms_DC')}))
    dump(M/'fits.csv',records)
    assert len({i['feature_sha']for i in records})==32
    for field in ['n','dc_seconds','heads_seconds','dc_bytes','heads_bytes','trace_paths','changed_DC']:
        stats[field]=sum(x[field]for x in records)
    for field in ['dc_mib','heads_mib','head_parameters','projection','adjoint','color','chroma','max_DC']:
        stats['max_'+field]=max(x[field]for x in records)
    audits=read(M/'export_audit.csv')
    assert all(x['alpha_equal']=='True'for x in audits)and len(audits)==128
    stats['exports']=len(audits)
    for p,key in [(M,'repeat'),(DEST,'cold_repeat')]:
        rows=read(p/'repeat.csv')
        stats[key]={k:max(float(v[k])for v in rows)for k in METRICS}
    (M/'audit.json').write_text(json.dumps(stats,indent=1))
    print(json.dumps(stats,indent=1))
    pilot=[]
    for name in ['pilot19','neural19','native19','adapt19','linear19','high19']:
        tab=aggregate(read(M/(name+'.csv')),['method'],METRICS[:4])
        base=next(x for x in tab if x['method']=='R18')
        for x in tab:
            if x!=base:pilot.append(dict(experiment=name,method=x['method'],**{k:x[k]-base[k]for k in METRICS[:4]}))
    dump(M/'pilot_summary.csv',pilot)
if __name__=='__main__':
    cameras_cached={s:cameras(s)for s in SCENES}
    table(unroll(),M);table(read(DEST/'views.csv'),DEST,True);diagnostics()
