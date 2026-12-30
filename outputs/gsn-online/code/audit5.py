"""Verify fixed prompts, 3D consistency, label accounting and model identities.
Output descriptive paired statistics. Disjoint row keys do not imply IID data.
"""
import sys,csv,json,hashlib,os,itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from compare_rbf import groups,physical,PAIR_KEYS,COUNTS
from stage5 import OUT,SCENES,post,net,path_for,pref,TMP
M=OUT/'metrics'
OLD=OUT.parent/'gsn-adaptive'
W=OUT.parents[1]/'work/interactive'
def read(name):
    with Path(name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def output(name,rows):
    if not rows:return
    with (M/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(z):return tuple(z[k] for k in PAIR_KEYS)
def groupby(r):
    yield from groups(r)
    if r['size']!='dtu' and r['direction']=='A' and r['source']=='True':yield 'five_'+r['scene']
    if r['source']=='True':yield 'source'
def desc(records):
    d={}
    for k in ('iou','norm_iou','precision','recall','coverage','n'):d[k if k!='n' else 'neurons']=float(np.mean([float(r[k]) for r in records]))
    for k in ('fp','fn','gt_px'):d[k]=sum(int(z[k]) for z in records)
    b=[int(r['bleed']) for r in records if r['bleed']!='']
    d.update(bleed=sum(b) if b else '',bleed_views=sum(t>0 for t in b) if b else '',
             nohit=sum(int(r['seed'])<0 for r in records),targets=len({(z['scene'],z['idx'])for z in records}))
    return d
def pair(group,k,t,qs,data):
    a=[data[k][q]for q in qs];b=[data[t][q]for q in qs]
    x=np.array([float(r['iou'])for r in a]);y=np.array([float(r['iou'])for r in b])
    d=y-x;eps=1.e-9;sc=np.array([physical(r)for r in a])
    drop=[float(d[sc!=i].mean()) for i in sorted(set(sc)) if any(sc!=i)]
    return dict(group=group,base=k,test=t,n=len(d),before=float(x.mean()),after=float(y.mean()),
       delta=float(d.mean()),win=int((d>eps).sum()),tie=int((np.abs(d)<=eps).sum()),loss=int((d<-eps).sum()),
       up10=int((d>.1).sum()),down10=int((d<-.1).sum()),worst=float(d.min()),best=float(d.max()),
       jack_min=min(drop) if drop else '',jack_max=max(drop) if drop else '')
def built(sc):
    return all((M/f'{prefix}_{sc}.csv').exists()for prefix in ['relative_v5','relative_paired','aligned','perf_v5'])
def metadata(sc,arm):
    src=OUT/f'models/training_{arm}_{sc}.json'
    tr=json.loads(src.read_text())
    f=tr['online'];meta=json.loads((OUT/f'models/graph_{arm}_{sc}.json').read_text())
    policy=OUT/f'models/{pref(arm)}{sc}.bin'
    assert digest(policy)==f['sha256'] and meta['model_sha256']==tr['model_sha256']
    n=tr['n']; assert n==meta['n']==f['n'] and f['exact_inheritance'] and policy.stat().st_size==n*3
    assert f['last']==tr['checkpoints'][0] and f['updates']>1
    u=np.fromfile(policy,'u1').reshape(3,-1)
    assert n==u.shape[1] and int((u[0]==0).sum())==f['window']['0']
    guide=tr['guidance'];lat=None
    if arm=='v5':
        lat=json.loads((OUT/f'models/aligned_{sc}.json').read_text())
        assert lat['n']==n and lat['exact_geometry'] and lat['exact_features']
        assert digest(OUT/f'models/aligned_{sc}.bin')==lat['model_sha256']
    return dict(arm=arm,scene=sc,initial=tr['start'],step=f['last'],n=n,exact=f['exact_inheritance'],
         epochs=f['updates'],supported=f['supported'],m1=int((u[0]==1).sum()),m3=int((u[0]==3).sum()),
         veto=int((u[1]>0).sum()),relay_change=int((u[2]!=53).sum()),aligned_support=lat['supported']if lat else '',
         aligned_m=lat['wait']if lat else '',aligned_veto=lat['stop']if lat else '',aligned_relay=lat['relay']if lat else '',
         births=guide['selected'],budget=guide['budget'],reallocated=guide['promoted'],
         promoted_splits=guide.get('promoted_splits',''),promoted_clones=guide.get('promoted_clones',''),
         seconds=tr['sec'],views=tr['view_digest'],input=tr['init_sha256'],model=tr['model_sha256'])
LOCAL_VIEW={key(z):z["local_view"] for z in read(OUT.parent/"gsn-rbf-pulse/metrics/scores_near.csv") if z["size"]=="dtu"}
def append(data,arm,rows,only=None):
    for r in rows:
        method=r['method']
        if only and method not in only:continue
        k=arm+'.'+method;q=key(r)
        if r["size"]=="dtu": assert r.setdefault("local_view",LOCAL_VIEW[q])==LOCAL_VIEW[q]
        assert q not in data[k] and r['arm'] in [arm,'guided'],(k,q)
        tp=int(r['gt_px'])-int(r['fn'])
        assert tp>=0 and int(r['px'])==tp+int(r['fp'])
        assert abs(float(r['iou'])-tp/(int(r['gt_px'])+int(r['fp'])))<1e-10
        assert float(r['recall'])<=float(r['coverage'])+1e-6
        if int(r['seed'])<0:assert int(r['n'])==0 and float(r['iou'])==0
        data[k][q]=r
def checkrows(data):
    reference=data['v4.guarded'];seeds={};hashes={}
    for name,rows in data.items():
        assert rows.keys()==reference.keys(),(name,len(rows),len(reference))
        for q,r in rows.items():
            v=reference[q]
            for k in ('name','size','x','y','src','view','gt_px','source'):assert r[k]==v[k],(q,k,name)
            s=(name.split('.')[0],q[:-1]);h=(name,q[:-1])
            assert seeds.setdefault(s,r['seed'])==r['seed']
            assert hashes.setdefault(h,(r['hash'],r['n']))==(r['hash'],r['n'])
    return len(reference),len({q[:-1] for q in reference})
def datasets(scenes):
    data=defaultdict(dict)
    for sc in scenes:
        append(data,'v4',read(OLD/f'metrics/results_guided_{sc}.csv'),['near','same','guarded','adaptive'])
        for arm in ['paired','v5']:
            append(data,arm,read(M/f'eval_{arm}_{sc}.csv'))
            append(data,arm,read(M/f'relative_{arm}_{sc}.csv'))
        append(data,'v5',read(M/f'aligned_{sc}.csv'))
    return data
def focused(scenes):
    fo=[]
    for sc in ['horse','garden']:
        if sc not in scenes:continue
        data=defaultdict(dict)
        append(data,'v4',read(OLD/f'metrics/results_guided_{sc}.csv'),['guarded'])
        for arm in ('paired','v5','key','geo','mass','input'):
            p=M/f'relative_{arm}_{sc}.csv'
            if not p.exists():continue
            append(data,arm,read(M/f'eval_{arm}_{sc}.csv'),['guarded','same','joint','online','near'])
            append(data,arm,read(p))
        checkrows(data)
        for m,d in data.items():
            for group in ['all','small','large','five','B','B_five','reverse_five']:
                z=[r for r in d.values()if group in groups(r)]
                if not z:continue
                ref=next(r for r in d.values()if r['source']=='True' and r['direction']=='A')
                a=m.split('.')[0]
                if a=='v4':source=OLD/f'metrics/results_guided_{sc}.csv'
                else:source=M/f'eval_{a}_{sc}.csv'
                rec=read(source)[0]
                fo.append(dict(scene=sc,config=m,group=group,n=len(z),psnr_A=rec['psnr'],gs=rec['n_gs'],**desc(z)))
    output('focused',fo)
def performance(scenes):
    stats=[]
    for sc in scenes:stats.extend(read(M/f'perf_v5_{sc}.csv'))
    names=['v4','near','guarded','joint','relative','aligned','aligned_scale']
    all_names=defaultdict(set)
    for z in stats:all_names[z['scene'],z['direction'],z['idx'],z['click']].add(z['method'])
    items=[]
    for g in ['all','common','small','large',*scenes]:
        for name in names:
            rows=[z for z in stats if z['method']==name and (g in ('all',z['size'],z['scene']) or
                (g=='common' and len(all_names[z['scene'],z['direction'],z['idx'],z['click']])==len(names)))]
            if not rows:continue
            ms=np.array([float(z['ms']) for z in rows])
            wall=sum(float(z['sum_wall_ms'])for z in rows)
            cpu=sum(float(z['sum_cpu_ms'])for z in rows)
            items.append(dict(group=g,method=name,n=len(ms),p50=float(np.median(ms)),
                p95=float(np.percentile(ms,95)),mean=float(ms.mean()),cpu_pct=100*cpu/wall))
    output('timing5',items)
    return items
def main(partial=False):
    scenes=[s for s in SCENES if (not partial or built(s))]
    assert scenes
    data=datasets(scenes)
    n,d=checkrows(data)
    reference=data['v4.guarded'];qs=defaultdict(list)
    for q,row in reference.items():
        for g in groupby(row):qs[g].append(q)
    if not partial:
        assert (n,d)==(761,402)
        for g,num in COUNTS.items():assert len(qs[g])==num
    pairs=[];summ=[];meta=[];centers=[];events=[];envs=[]
    for sc in scenes:
        for a in ['paired','v5','key','geo','mass','input']:
            if a in ['paired','v5'] or (OUT/f'models/training_{a}_{sc}.json').exists():
                meta.append(metadata(sc,a))
    for sc in scenes:
        rows=[z for z in meta if z['scene']==sc]
        assert len({z['input'] for z in rows})==1
        for pair0 in [('paired','v5'),('key','geo','mass','input')]:
            assert len({z['views']for z in rows if z['arm']in pair0})<=1
        for a in ['v5','paired']:
            rows=read(M/f'trace_{a}_{sc}.csv')
            if a=='v5':rows+=[z for z in read(M/f'aligned_{sc}.csv')if z['source']=='True' and z['method']=='aligned' and int(z['seed'])>=0]
            for method in ('joint','online','adaptive','guarded','aligned'):
                chosen=[z for z in rows if z['method']==method and int(z['seed'])>=0]
                if not chosen:continue
                for route in ('local','relay'):
                    c=[z for z in chosen if int(z['second'])==(route=='relay')]
                    events.append(dict(scene=sc,arm=a,method=method,route=route,queries=len(c),
                        delayed=sum(int(z['delayed'])for z in c),delayed_calls=sum(int(z['delayed'])>0 for z in c),
                        veto=sum(int(z['blocked'])for z in c),veto_calls=sum(int(z['blocked'])>0 for z in c),
                        diff_relay=sum(int(z['different_relay']) for z in c)))
    contrasts=[('v4.guarded',m)for m in data if m!='v4.guarded']
    contrasts+=[('paired.'+m,'v5.'+m) for m in ('same','guarded','online','joint','relative')]
    contrasts+=[(a+'.'+x,a+'.'+y)for a in ('paired','v5') for x,y in [
        ('same','lag'),('same','veto'),('same','online'),('guarded','online'),('adaptive','online'),('online','joint'),
        ('same','route'),('route','joint'),('joint','relative'),('near','joint'),('near','relative')]]
    contrasts+=[('v5.'+x,'v5.'+y) for x,y in [('near','aligned_scale'),('joint','aligned'),
        ('aligned','aligned_scale'),('relative','aligned_scale'),('joint','aligned_scale'),
        ('route','aligned_lag'),('route','aligned_stop'),('route','aligned'),('aligned_lag','aligned')]]
    for group,subset in qs.items():
        for m,frame in data.items():
            summ.append(dict(group=group,config=m,n=len(subset),**desc([frame[q] for q in subset])))
        for x,y in contrasts:
            pairs.append(pair(group,x,y,subset,data))
    for g in ('all','small','large','five','B','B_five'):
        for name in ['v5.joint','v5.relative','v5.aligned_scale','v5.guarded','paired.guarded']:
            for e in sorted({physical(reference[q])for q in qs[g]}):
                k=[q for q in qs[g]if physical(reference[q])!=e]
                if not k:continue
                envs.append(dict(excluded=e,**pair(g,'v4.guarded',name,k,data)))
    for q,r in reference.items():
        if r['direction']!='A' or r['click']!='0':continue
        row={k:r[k]for k in ('scene','idx','name','size','src','view','source','x','y','gt_px')}
        row.update({k:float(frame[q]['iou'])for k,frame in data.items()})
        row.update(coverage_v4=r['coverage'],coverage_v5=data['v5.joint'][q]['coverage'])
        centers.append(row)
    for key0,rows in [('summary5',summ),('pairs5',pairs),('geometry5',meta),('center5',centers),('activation5',events),('sensitivity5',envs)]:output(key0,rows)
    focused(scenes);performance(scenes)
    included=len(data)-4
    print('verified',len(scenes),'scenes',n,'projections',d,'queries',len(centers),'centers',included,'new methods x arms',included*n,'projected masks')
    ks='v4.guarded paired.guarded v5.guarded v5.joint v5.relative v5.aligned v5.aligned_scale v5.near'.split()
    print(*ks)
    for g in ['all','small','large','five','B','B_five','reverse','scan24','scan97','scan97_clean',*scenes[:6]]:
        z=[x for x in summ if x['group']==g]
        if not z:continue
        print(f'{g:<13}',*(f"{next(x['iou'] for x in z if x['config']==k)*100:5.2f}" for k in ks))
if __name__=='__main__':main('--partial' in sys.argv)
