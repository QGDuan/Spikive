"""Paired, CPU-only V8 reports, without rerendering. Run bash code/stat8.sh [tags].

The first 19 groups follow table6.group verbatim. A scene is the evaluation
unit, with room/lounge merged for cluster diagnostics. No cutoff is used to
select methods. IoU, precision, recall, gaps and margins are fractions.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from statistics import fmean

import numpy as np

import audit8 as A
from audit8 import HOME,PRED,V6,V7,SCENES,REFS,table6,eval6,require

TEACHERS=('live','sam1','sam2','dinov3','radio')
GROUPS=('all','small','large','five','B','reverse','in','out','horse','garden','room',
        'truck','bonsai','lounge','plate','handle','scan97','scan97_clean','scan24')
PROBES=('all','small','large','five','B','reverse','large_five','large_B','large_reverse',
        'B_five','reverse_five','reverse_cross')
FOCUS=('all','small','large','five','B','reverse','horse_large','garden_large','plate','handle',
       'scan24','scan97')
EPS=1.e-9


def baseline(tag):
    prefix=tag.split('_',1)[0]
    full=prefix+'_full'if prefix in TEACHERS[1:] else 'observed'
    return full,full+'_fit' if full!='observed'else None


def native_path(suffix):
    return suffix=='native'or suffix.startswith('native_')or suffix.endswith('_native')


def groups(row):
    yield from table6.group(row)
    yield 'all_projections'
    sc=row['scene'];src=row['source']=='True';first=row['direction']=='A';mid=row['click']=='0'
    if src:yield 'all_queries'
    if first and mid:yield 'centers'
    if row['size']=='dtu':
        yield sc+('_A' if src else '_B')
        if sc=='scan97'and row['view']=='14':yield 'scan97_14'
        return
    if first:
        label='five' if src else 'B_five'
        center='all' if src else 'B'
    else:
        label='reverse_five' if src else 'reverse_cross_five'
        center='reverse' if src else 'reverse_cross'
    size=row['size']
    yield size+'_'+label
    if mid and center!='all':yield size+'_'+center
    if label!='five':yield label
    if mid and center=='reverse_cross':yield center
    if first and src and mid:yield sc+'_'+size
    if sc in ('garden','horse') and size=='large':
        yield sc+'_large_'+label
        if mid and center!='all':yield sc+'_large_'+center
    focus={('truck','7'):'plate',('bonsai','0'):'handle'}.get((sc,row['idx']))
    if focus:
        yield focus+'_'+label
        if mid and center!='all':yield focus+'_'+center


def records(sc,tag,directory,check_masks=False):
    rs=[r for r in eval6.read_csv(directory/f'{sc}.csv') if r['method']==tag]
    data=A.check_rows(sc,tag,rs)
    if check_masks:
        for filename,key in A.masks(sc).items():
            with np.load(directory/'masks'/filename,allow_pickle=False)as z:
                A.check_mask(sc,filename,tag,data[key],z)
    return data


def old_ids(tag):
    f=V6/'metrics/ids6.csv'if tag=='observed'else V7/f'metrics/ids_{REFS[tag].name}.csv'
    data={}
    for r in eval6.read_csv(f):
        if r['method']!=tag:continue
        k=tuple(str(r[f])for f in eval6.KEYS)
        require(k not in data,'duplicate reference click')
        data[k]=(int(r.get('count',r.get('n'))),r.get('sha',r.get('sha256')))
    require(len(data)==402,f'{tag}: click count')
    return data


def load(root,tags,pred_dir,check_masks):
    scores={};ids={};progress=[]
    for tag,path in REFS.items():
        scores[tag]={};ids[tag]=old_ids(tag)
        for sc in SCENES:
            d=records(sc,tag,path,check_masks)
            for r in d.values():
                require(ids[tag][tuple(r[f]for f in eval6.KEYS)][0]==int(r['n']),f'{sc}/{tag} ID count')
            scores[tag].update(d)
    found=sorted(p.name for p in (root/'eval').glob('*/')if (p/'.score8').is_dir())
    for tag in list(dict.fromkeys(tags or found)):
        A.check_tag(tag)
        dst=root/'eval'/tag;valid=[]
        for sc in SCENES:
            src=pred_dir/tag/f'{sc}.npz'
            if A.valid(dst,sc,src if src.exists()else None):valid.append(sc)
        progress.append(dict(method=tag,valid_scenes=len(valid),projections=sum(len(A.reference(sc))for sc in valid),
                             missing=' '.join(sc for sc in SCENES if sc not in valid)))
        if len(valid)!=len(SCENES):continue
        scores[tag]={};ids[tag]={}
        for sc in SCENES:
            d=records(sc,tag,dst,check_masks);scores[tag].update(d)
            obj=json.loads(A.receipt(dst,sc).read_text())
            clicks=[r for r in d.values()if r['source']=='True']
            require(len(clicks)==len(obj['query_sha256']),f'{tag}: receipt count')
            for r,h in zip(clicks,obj['query_sha256']):
                ids[tag][tuple(r[f]for f in eval6.KEYS)]=(int(r['n']),h)
    for tag,d in scores.items():
        require(len(d)==761 and len(ids[tag])==402,f'{tag}: incomplete')
        require(list(d)==list(scores['observed']) and set(ids[tag])==set(ids['observed']),f'{tag}: mismatched clicks')
    return scores,ids,progress


def paired_directions(d):
    return dict(wins=int(np.sum(d>EPS)),ties=int(np.sum(abs(d)<=EPS)),losses=int(np.sum(d< -EPS)))


def summarize(scores,indices):
    tags=list(scores)
    arr={tag:{f:np.array([float(row[f] or 0) for row in data.values()]) for f in
              ('iou','precision','recall','coverage','norm_iou','fp','fn','bleed','n')}for tag,data in scores.items()}
    results=[]
    for g,ix in indices.items():
        for tag,v in arr.items():
            ref,fit=baseline(tag)
            teacher,_,suffix=tag.partition('_')
            native=teacher+'_native_base' if native_path(suffix)else ''
            y=v['iou'][ix];delta=y-arr['observed']['iou'][ix]
            row=dict(group=g,method=tag,n=len(ix),iou=y.mean(),
                     precision=v['precision'][ix].mean(),recall=v['recall'][ix].mean(),
                     bleed=int(v['bleed'][ix].sum())if g.startswith('scan')else '',
                     coverage=v['coverage'][ix].mean(),fp=int(v['fp'][ix].sum()),fn=int(v['fn'][ix].sum()),
                     delta_observed=delta.mean(),**paired_directions(delta),
                     delta_base=(y-arr[ref]['iou'][ix]).mean(),
                     delta_fit=(y-arr[fit]['iou'][ix]).mean()if fit else '',
                     base=ref,fit=fit or '',norm_iou=v['norm_iou'][ix].mean(),mean_points=v['n'][ix].mean(),
                     native_base=native,delta_native_base=(y-arr[native]['iou'][ix]).mean() if native in arr else '')
            results.append(row)
    return arr,results


def comparisons(tags):
    for tag in tags:
        if tag=='observed':continue
        ref,fit=baseline(tag)
        yield 'observed','observed',tag
        if ref!='observed' and tag!=ref:yield 'teacher',ref,tag
        if fit and fit!=tag and tag not in REFS:yield 'refit',fit,tag
        if tag in REFS:continue
        teacher,_,suffix=tag.partition('_')
        if teacher not in TEACHERS:continue
        native=native_path(suffix)
        prefix=teacher+('_native_'if native else '_')
        kind='native_'if native else ''
        if prefix+'base'!=tag and prefix+'base'in tags:yield kind+'rerun',prefix+'base',tag
        if suffix in ('split','native'):
            for variant,test in [('sel','add_stop'),('stop','add_selector')]:
                if prefix+variant in tags:yield kind+test,prefix+variant,tag
        if native:
            # Both the dictionary graph and the base propagation rule change.
            # This contrast applies to the whole path, not the graph alone.
            previous=teacher+'_'+(suffix.removesuffix('_native') if suffix.endswith('_native')
                                  else suffix.partition('_')[2]or 'split')
            if previous in tags:yield 'native_path',previous,tag
        if suffix in ('refine','refine_native'):
            old=teacher+('_native' if native else '_split')
            if old in tags:yield 'refinement',old,tag
        if suffix in ('visible','learned','native_visible','native_learned'):
            old=teacher+('_native' if native else '_split')
            if old in tags:yield 'stop_rule',old,tag
            if suffix.endswith('learned')and prefix+'visible'in tags:
                yield 'learned_vs_visible',prefix+'visible',tag
        if suffix=='prompt':
            for previous in ('split','native'):
                old=teacher+'_'+previous
                if old in tags:yield 'prompt_path',old,tag
        if suffix in ('balanced','rawstop') and prefix+'anchor'in tags:
            yield ('anchor_weight'if suffix=='balanced'else 'anchor_stop'),prefix+'anchor',tag
        if suffix=='rawstop' and prefix+'split'in tags:
            yield 'anchor_selector',prefix+'split',tag
        if suffix=='cascade':
            for source,name in [('balanced','conditional_stop'),('split','conditional_path')]:
                if prefix+source in tags:yield name,prefix+source,tag


def physical(scene):
    return 'room'if scene=='lounge'else scene


@lru_cache(None)
def cluster_arrays(n):
    # Enumerate all ordered cluster resamples. Never treat neighboring views or
    # repeated clicks as independent samples. At most 5**5 regular resamples.
    draws=np.array([np.bincount(a,minlength=n) for a in product(range(n),repeat=n)])
    signs=np.array(list(product((-1,1),repeat=n)),dtype=float)
    return draws,signs


def clustered(d,ix,keys,labels):
    by=defaultdict(list)
    for i,j in enumerate(ix):by[physical(keys[j][0])].append(i)
    scenes=[]
    for name,items in by.items():
        sub=d[items]
        scenes.append(dict(**labels,physical=name,n=len(sub),delta=sub.mean(),**paired_directions(sub)))
    n=len(by)
    if n<2:return scenes,None
    require(n<=5,'DTU must stay outside regular physical groups')
    counts=np.array([len(k)for k in by.values()])
    sums=np.array([d[k].sum()for k in by.values()])
    avg=sums/counts
    samples,signs=cluster_arrays(n)
    bootstrap=(samples@sums)/(samples@counts)
    lower,upper=np.percentile(bootstrap,[2.5,97.5])
    weighted=d.mean()
    perm=signs@sums/counts.sum()
    omitted=(sums.sum()-sums)/(counts.sum()-counts)
    return scenes,dict(**labels,n=len(d),physical_groups=n,delta=weighted,delta_physical=avg.mean(),
              cluster_draws=len(bootstrap),lower=lower,upper=upper,lower_one_sided=np.percentile(bootstrap,5),
              p_two_sided=float(np.mean(abs(perm)>=abs(weighted)-1.e-12)),sign_flips=len(perm),
              better=int((avg>EPS).sum()),worse=int((avg< -EPS).sum()),worst=min(avg),best=max(avg),
              worst_group=list(by)[int(avg.argmin())],loo_min=min(omitted),loo_max=max(omitted),
              required_margin=max(0.,-np.percentile(bootstrap,5)),worst_group_loss=max(0.,-min(avg)))


def analyze(arr,indices,keys):
    pairs=[];physical_rows=[];uncertainty=[];interaction=[];focus=[]
    for kind,a,b in comparisons(arr):
        delta=arr[b]['iou']-arr[a]['iou']
        watch={g:delta[indices[g]].mean() for g in FOCUS}
        focus.append(dict(test=kind,reference=a,method=b,**watch,
                          worst_group=min(watch,key=watch.get),worst_delta=min(watch.values()),
                          regressions=' '.join(g for g,d in watch.items()if d< -EPS),
                          **{'extra_bleed_'+g:int((arr[b]['bleed'][indices[g]]-arr[a]['bleed'][indices[g]]).sum())
                             for g in ('scan24','scan97')}))
        for g,ix in indices.items():
            label=dict(test=kind,reference=a,method=b,group=g)
            d=delta[ix]
            pairs.append(dict(**label,n=len(d),iou0=arr[a]['iou'][ix].mean(),iou1=arr[b]['iou'][ix].mean(),
                              delta=d.mean(),**paired_directions(d),low=d.min(),high=d.max(),
                              precision_delta=(arr[b]['precision'][ix]-arr[a]['precision'][ix]).mean(),
                              recall_delta=(arr[b]['recall'][ix]-arr[a]['recall'][ix]).mean(),
                              extra_fp=int((arr[b]['fp'][ix]-arr[a]['fp'][ix]).sum()),
                              extra_fn=int((arr[b]['fn'][ix]-arr[a]['fn'][ix]).sum()),
                              extra_bleed=int((arr[b]['bleed'][ix]-arr[a]['bleed'][ix]).sum())if g.startswith('scan')else ''))
            if g in PROBES:
                grouped,uncertain=clustered(d,ix,keys,label)
                physical_rows.extend(grouped)
                if uncertain:uncertainty.append(uncertain)
    for teacher,native in product(TEACHERS,(False,True)):
        prefix=teacher+('_native' if native else '')
        names=[prefix+'_'+s for s in ('base','sel','stop')]+[prefix if native else prefix+'_split']
        if not all(m in arr for m in names):continue
        base,sel,stop,split=[arr[tag]['iou']for tag in names]
        for g,ix in indices.items():
            interaction.append(dict(teacher=teacher,path='native'if native else 'shared',
                               reference=names[0],method=names[-1],group=g,n=len(ix),selector=(sel-base)[ix].mean(),
                               stopping=(stop-base)[ix].mean(),combined=(split-base)[ix].mean(),
                               interaction=(split-sel-stop+base)[ix].mean()))
    return [('stat8_pairs',pairs),('stat8_physical',physical_rows),('stat8_inference',uncertainty),
            ('stat8_focus',focus),('stat8_interactions',interaction)]


def indexed(data):
    indices={k:[]for k in GROUPS}
    for i,r in enumerate(data.values()):
        labels=list(groups(r))
        require(len(set(labels))==len(labels),'duplicate group assignment')
        for label in labels:indices.setdefault(label,[]).append(i)
    expected={'all':43,'small':26,'large':17,'five':215,'B':34,'reverse':34,'scan24':32,'scan97':4,
              'plate':1,'handle':1,'horse_large':3,'garden_large':2,'all_queries':402,'all_projections':761,'centers':113}
    for k,n in expected.items():require(len(indices[k])==n,f'{k}: protocol changed')
    return {k:np.array(v,dtype=int)for k,v in indices.items() if v}


def timing(folder,scores,ids):
    path=folder/'timing8.csv'
    if not path.is_file():return []
    groups=defaultdict(lambda:defaultdict(dict))
    for r in eval6.read_csv(path):
        tag=r['method'];sc=r['scene']
        if tag not in scores:continue
        i=int(r['index']);d=groups[tag][sc]
        require(i not in d and sc in SCENES,f'duplicate or unknown timing {tag}/{sc}/{i}')
        d[i]=r
    results=[]
    for tag,items in groups.items():
        combined=[]
        for sc in (*SCENES,'all'):
            if sc=='all':
                if len(combined)!=402:continue
                rows=combined
            else:
                q=[r for r in scores[tag].values()if r['scene']==sc and r['source']=='True']
                if len(items[sc])<len(q):continue
                idx=sorted(items[sc])
                require(idx==list(range(len(q))),f'{tag}/{sc}: unexpected timing sequence')
                rows=[items[sc][j]for j in idx]
                for a,b in zip(rows,q):
                    k=tuple(b[f] for f in eval6.KEYS)
                    count,sha=ids[tag][k]
                    require(all(a[f]==b[f]for f in eval6.KEYS if f in a)
                            and int(a['count'])==count and a.get('sha256',sha)==sha,
                            f"{tag}/{sc}/{a['index']}: timings not aligned with scored selections")
                combined.extend(rows)
            ms=np.array([float(z['ms'])for z in rows]);cpu=np.array([float(z['cpu_ms'])for z in rows])
            require(np.isfinite(ms).all() and np.isfinite(cpu).all() and ms.min()>0 and cpu.min()>=0,
                    f'invalid timing {sc}/{tag}')
            results.append(dict(method=tag,scene=sc,n=len(rows),p50_ms=np.median(ms),p95_ms=np.percentile(ms,95),
                                mean_ms=ms.mean(),cpu_pct=100*cpu.sum()/ms.sum(),mean_cpu_ms=cpu.mean(),
                                mean_points=fmean(int(z['count'])for z in rows),
                                mean_layers=fmean(int(z['layers'])for z in rows)if 'layers'in rows[0]else '',
                                mean_blocked=fmean(int(z['blocked'])for z in rows)if 'blocked'in rows[0]else ''))
    return results


def run(root,tags,pred_dir,check_masks=False):
    scores,ids,progress=load(root,tags,pred_dir,check_masks)
    indices=indexed(scores['observed'])
    arr,summary=summarize(scores,indices)
    tables=analyze(arr,indices,list(scores['observed']))
    out=root/'metrics'
    repro=[]
    for m in scores:
        if m in REFS:continue
        base,_=baseline(m)
        for sc in (*SCENES,'all'):
            clicks=[k for k in ids[m]if sc=='all' or k[0]==sc]
            projections=[k for k in scores[m]if sc=='all'or k[0]==sc]
            repro.append(dict(method=m,reference=base,scene=sc,clicks=len(clicks),projections=len(projections),
                              equal_id_hash=sum(ids[m][k]==ids[base][k]for k in clicks),
                              equal_metrics=sum(all(scores[m][k][f]==scores[base][k][f]for f in ('iou','precision','recall','fp','fn','bleed')) for k in projections),
                              max_abs_gap=max(abs(float(scores[m][k]['iou'])-float(scores[base][k]['iou']))for k in projections)))
    tables.extend([('stat8_progress',progress),('audit8_replay',repro),('stat8_timing',timing(out,scores,ids))])
    for name,table in tables:
        path=out/f'{name}.csv'
        if table:A.save_csv(path,table)
        elif path.exists():path.unlink()
    A.save_csv(out/'summary8.csv',summary)
    print('method',*FOCUS)
    for m,x in arr.items():
        print(m,*[f"{100*x['iou'][indices[g]].mean():.2f}"for g in FOCUS])
    print('complete',len(scores),'methods, 402 prompts, 761 projections, 113 centers each')
    for z in progress:
        if z['missing']:print('omitted incomplete method',z['method'],z['missing'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='*')
    p.add_argument('--root',type=Path,default=HOME)
    p.add_argument('--pred-dir',type=Path,default=PRED)
    p.add_argument('--verify-masks',action='store_true')
    args=p.parse_args()
    root=A.check_root(args.root)
    with A.lock(root):run(root,args.tags,args.pred_dir,args.verify_masks)
