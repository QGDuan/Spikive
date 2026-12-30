"""Audit only. Never imported in training or decoding. Run on CPU via
source outputs/gsn-online/code/env5.sh && "$py" "$b/code/diagnose_v4.py".
V4 numbers come from saved 3D alpha projections. Scale5 diagnostics additionally
report nearest-winner proxies, not official projection scores.
"""
from pathlib import Path
import csv, hashlib, json, statistics, time, gc
import numpy as np
from temporal import Temporal
from scale5 import Scale5
OUT=Path(__file__).resolve().parents[1]
M=OUT/'metrics'
V4=OUT.parent/'gsn-adaptive/metrics'
W=OUT.parents[1]/'work/interactive'
SCENES=('horse','garden','truck','room','lounge','bonsai','scan24','scan97')
def rows(f):
    with (V4/f'{f}.csv').open(encoding='utf-8-sig') as fp:
        yield from csv.DictReader(fp)
def save(f,a):
    with (M/f'diagnose_v4{f}.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        wr=csv.DictWriter(fp,list(a[0]))
        wr.writeheader();wr.writerows(a)
def key(z):
    return tuple(z[k] for k in ('scene','direction','idx','click','src'))
def source(a,sc):
    return {key(z):z for z in rows(f'results_{a}_{sc}') if z['method']=='same' and z['source']=='True'}
def mean(v):return float(statistics.fmean(v))
def analysis():
    fresh={(z['scene'],'A',z['idx'],z['click'],z['src']):float(z['fresh_iou'])
           for z in rows('iteration_pairs') if z['source']=='True' and z['scene']!='scan24'}
    tab=[]
    for sc in SCENES:
        choices={a:source(a,sc) for a in ['old','control','guided']}
        for out,name in [('rbf','rbf'),('v4','guarded')]:
            choices[out]={key(z):z for z in rows(f'results_guided_{sc}') if z['method']==name and z['source']=='True'}
        ev={key(z):z for z in rows(f'trace_guided_{sc}') if z['method']=='guarded'}
        assert all(set(g)==set(ev) for g in choices.values())
        for k,t in ev.items():
            z=choices['v4'][k]
            rec={i:z[i] for i in ('scene','name','idx','size','direction','click','src','x','y','gt_px','seed')}
            for arm,lookup in choices.items():
                q=lookup[k];rec[arm]=float(q['iou'])
                assert (z['x'],z['y'])==(q['x'],q['y'])
            rec['fresh']=fresh.get(k,'')
            for arm in ('old','v4'):
                for col in ('precision','recall','coverage','norm_iou','a_gt'):rec[arm+'_'+col]=float(choices[arm][k][col])
                for col in ('n','px','fp','fn'):rec[arm+'_'+col]=int(choices[arm][k][col])
            for col in ('second','first_n','delayed','blocked','waves','reads','effective_views'):rec[col]=int(t[col])
            rec.update(change=rec['v4']-rec['old'],route=rec['guided']-rec['rbf'],
                       density=rec['guided']-rec['control'],timing=rec['v4']-rec['guided'])
            assert rec['v4_recall']<=rec['v4_coverage']+1e-7
            tab.append(rec)
    assert len(tab)==402
    save('_source',tab)
    front=[r for r in tab if r['direction']=='A' and r['size']!='dtu']
    center=[r for r in front if r['click']=='0']
    assert (len(front),len(center))==(215,43)
    grouped=[]
    for split,base in [('center',center),('five',front)]:
        for tag,test in [
                ('all',lambda r:True),('horse',lambda r:r['scene']=='horse'),
                ('horse_excl_front_plaque',lambda r:r['scene']=='horse' and r['idx']!='1'),
                ('garden',lambda r:r['scene']=='garden'),
                ('garden_excl_dry_flower',lambda r:r['scene']=='garden' and r['idx']!='1'),
                ('small',lambda r:r['size']=='small'),('large',lambda r:r['size']=='large'),
                ('small_excl_two',lambda r:r['size']=='small' and (r['scene'] not in ('horse','garden') or r['idx']!='1')),
                ('garden_dry_flower',lambda r:r['scene']=='garden' and r['idx']=='1'),
                ('horse_front_plaque',lambda r:r['scene']=='horse' and r['idx']=='1')]:
            take=[z for z in base if test(z)]
            vals={i:mean(r[i] for r in take) for i in ('old','fresh','control','guided','v4','rbf','change','timing','route','density','v4_coverage','v4_norm_iou')}
            rec=dict(sample=split,group=tag,n=len(take),**vals,wins=sum(r['change']>0 for r in take),
                     losses=sum(r['change']<0 for r in take),misses=sum(r['seed']=='-1' for r in take))
            grouped.append(rec)
            print(f"{split}/{tag}",len(take),*[f"{100*vals[k]:.2f}" for k in ('old','fresh','control','guided','v4','change')])
    save('_groups',grouped)
    return tab
def slow_circuit(graph,seed,mask,window):
    """Independent wave-sum implementation. Accumulates all pulses per tick."""
    row=graph[2:3+int(graph[0])];edge=graph[len(row)+2:]
    fired={seed};wave={seed};past=[];tick=1;trace={}
    while wave:
        arrivals={}
        for i in wave:
            for e in edge[row[i]:row[i+1]]:
                j=int(e)>>12
                if j not in fired and mask[j]:
                    arrivals[j]=arrivals.get(j,0)+(int(e)&4095)
        wave={j for j,x in arrivals.items()
              if x+sum(prev.get(j,0) for prev in past[:int(window[j])])>=4095}
        fired.update(wave);past=([arrivals]+past)[:3];trace[tick]=len(wave);tick+=1
    return fired,len(trace)
def replay(tab):
    trials=[];examples=[];meta={};covariates=[]
    for sc in SCENES:
        path=next((W/f'adaptive/guided/{sc}/samples').glob('*'))
        d=Temporal(sc,path/'net')
        target=path/'obs/scene.npz'
        digest=hashlib.sha256(target.read_bytes()).hexdigest()
        before=time.perf_counter();s=Scale5(sc,d,path);dt=time.perf_counter()-before
        src=[r for r in tab if r['scene']==sc]
        pick={t:np.load(path/f'obs/pick{t}.npz')['ids'] for t in set(z['src'] for z in src)}
        X=np.load(target)['xyz']
        import context
        context.DATA=path/'net/tokens'
        C=context.Context(sc)
        validated=0
        for r in src:
            seed=int(r['seed']);idt=r['src'];j=r['idx'];pixels=pick[idt]
            assert seed==int(pixels[int(r['y']),int(r['x'])])
            base=d.click(seed,'guarded')[0]
            assert len(base)==r['v4_n']
            q=s.click(seed,base);rec=s.trace()
            slot=[r[k] for k in ('scene','name','idx','direction','click','src','x','y','seed')]
            if seed<0:
                assert all(len(x)==0 for x in q.values());continue
            n=rec['candidate_n'];cand=s.scratch[:n].copy()
            for ids in [base,cand,*q.values()]:
                assert ids.dtype==np.int32 and ids[0]==seed and ids.max()<d.n and ids.min()>=0 and len(np.unique(ids))==len(ids)
            lookup=np.zeros(d.n,bool);lookup[q['proposal']]=True
            assert lookup[cand].all(),(sc,seed)
            t=time.perf_counter_ns();z=s.click(seed,base,direct=False);cost=(time.perf_counter_ns()-t)/1e6
            assert np.array_equal(q['scale'],z['scale']) and s.trace()==rec
            if validated==0 or (sc in ('horse','garden') and j=='1' and r['click']=='0' and r['direction']=='A'):
                # Native conditional pulse has to match a separate Python recurrence.
                expected,waves=slow_circuit(d.remote,seed,lookup,s.window)
                assert expected==set(map(int,cand)) and waves==rec['waves']
                labels,alpha,mass,ll=s.posterior(seed)
                yes=np.zeros(d.n,'f4');tot=yes.copy()
                for v,(quality,code,bits,loc,confidence) in enumerate(C.tables):
                    k=int(labels[v])
                    if k<=0 or alpha[v]<=0:continue
                    hit=(((bits[:,(k-1)//8]>>(7-(k-1)%8))&1)[loc]).astype(bool)
                    weight=confidence.astype('f4')*np.float32(alpha[v]/255.)
                    yes+=weight*hit;tot+=weight
                    if sc in ('horse','garden') and j=='1':
                        part=np.flatnonzero(hit&(confidence>=128))
                        covariates.append(dict(scene=sc,seed=seed,view_slot=v,label=k,quality=int(quality[k]),
                        seed_confidence=int(confidence[seed]),visible=len(part),weighted_support=mass[v],
                        mean_cosine=float(np.mean(s.f[part]@s.f[seed])) if len(part) else 0.,
                        fit_ll=ll[v],posterior_weight=alpha[v]))
                ref=(yes*100>s.cut*(tot+.5));ref[seed]=True
                assert np.array_equal(lookup,ref)
                validated+=1
            # All references enter only after decoding.
            gt=np.load(W/f'rbf/evaluation/{sc}_{j}_{idt}.npz')['gt']
            assert gt.sum()==int(r['gt_px'])
            proxy={}
            for name,ids in [('base',base),('candidate',cand),*q.items()]:
                lookup.fill(False);lookup[ids]=True
                pred=lookup[pixels]&(pixels>=0)
                proxy[name+'_winner_iou']=float((pred&gt).sum()/(pred|gt).sum())
            if r['click']=='0' and r['direction']=='A' and sc in ('horse','garden'):
                from rbf_engine import Packed
                local=Packed(path/'net/models'/f'{sc}_rbf.bin').click(seed)[0]
                for arm,ids in [('base',base),('candidate',cand),('rbf',local)]:
                    distances=np.linalg.norm(X[ids]-X[seed],axis=1)
                    examples.append(dict(scene=sc,name=r['name'],arm=arm,seed=seed,n=len(ids),
                                    mean_cosine=float((s.f[ids]@s.f[seed]).mean()),
                                    **{f'dist_q{k}':float(np.percentile(distances,k)) for k in [25,50,75,95]}))
            trials.append(dict(zip(('scene','name','idx','direction','click','src','x','y','seed'),slot),
                               size=r['size'],**rec,**proxy,extra_ms=cost))
        assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
        meta[sc]=dict(n=s.n,rank=s.rank,validated=validated,pooled_s=dt,feature_file_sha256=digest,
                      views=s.k,cache_bytes=sum(a.nbytes for a in vars(s).values() if isinstance(a,np.ndarray)))
        print(sc,'checks',validated,'elapsed',time.perf_counter()-before,flush=True)
        del C,d,s,pick,X;gc.collect()
    save('_winner_proxy',trials);save('_geometry',examples);save('_teacher',covariates)
    assert len(trials)==393
    for mode in ('center','small','large','five','all_valid'):
        group=[z for z in trials if mode=='all_valid' or
               (z['size']!='dtu' and z['direction']=='A' and (mode=='five' or
               (z['click']=='0' and mode in ['center',z['size']])))]
        delta=np.array([z['scale_winner_iou']-z['base_winner_iou'] for z in group])
        score=dict(valid=len(group),changed=sum(z['route']=='conditional' for z in group),
                   winner_delta=float(delta.mean()),wins10=int((delta>.1).sum()),losses10=int((delta<-.1).sum()),
                   extra_ms_median=float(np.median([z['extra_ms'] for z in group])))
        meta[mode]=score
        print(mode,score)
    (M/'diagnose_v4_validation.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':replay(analysis())
