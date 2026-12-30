"""Aggregate predeclared scene-paired summaries of the two independent splits."""
from collections import defaultdict
from statistics import mean,stdev
from itertools import product
import json,sys
from r10_pack import ROOT,V9,STORE,base,SCENES,ARMS
from pathlib import Path
import numpy as np
M=ROOT/'metrics';R=ROOT/'render'
KEYS=('psnr','ssim','edge_f1','edge_mae','mae','coverage','alpha')
SEQ=['raw','aligned','consensus','v8','v9_rgb','warm','rgb','safe_rgb']
BUNDLES={'v9_four':['v9_'+t for t in ARMS[1:]],'v9d_four':['v9d_'+t for t in ARMS[1:]],'direct_four':list(ARMS[1:]),'safe_four':['safe_'+t for t in ARMS[1:]]}
HISTORY=SEQ+sum(BUNDLES.values(),[])
def save(key,rows):
    if rows:base.write_csv(M/f'r10_{key}.csv',rows)
def avg(rows):
    return {key:mean(float(x[key])for x in rows)for key in KEYS}
def summarize(table):
    names=HISTORY+list(BUNDLES)
    grouped=[];overall=[]
    for key in names:
        block=[]
        for sc in SCENES:
            parts=BUNDLES.get(key,[key])
            if not all((sc,p)in table for p in parts):continue
            values=avg([avg(table[sc,p])for p in parts])
            v9=avg(table[sc,'v9_rgb'])
            block.append(dict(scene=sc,method=key,n=len(table[sc,parts[0]]),teachers=len(parts),**values,**{'vs_v9_rgb_'+k:values[k]-v9[k]for k in KEYS}))
        grouped.extend(block)
        if len(block)==len(SCENES):
            overall.append(dict(method=key,scenes=len(block),cameras=sum(q['n']for q in block),teachers=block[0]['teachers'],**avg(block),
                **{'vs_v9_rgb_'+k:mean(q['vs_v9_rgb_'+k]for q in block)for k in KEYS},
                **{'wins_'+k:sum(q['vs_v9_rgb_'+k]>0 for q in block)for k in ['psnr','ssim','edge_f1']}))
    return grouped,overall
def paired(differences,left,right,key):
    d=np.array(differences,dtype='f8')
    t=np.asarray(list(product((-1,1),repeat=len(d))))@d/len(d)
    return dict(left=left,right=right,metric=key,mean=d.mean(),sd=d.std(ddof=1),positive=(d>0).sum(),
                sign_test_two_sided=float((np.abs(t)>=abs(d.mean())-1.e-14).mean()),**dict(zip(SCENES,d)))
def contrasts(grouped):
    cases=[('aligned','raw'),('consensus','aligned'),('v8','consensus'),('warm','v9_rgb'),('rgb','warm'),('rgb','v9_rgb'),
           ('safe_rgb','rgb'),('safe_rgb','v9_rgb'),('safe_four','v9_four'),('safe_four','v9d_four'),('safe_four','direct_four'),
           ('safe_four','safe_rgb'),('direct_four','rgb')]+[(f'safe_{key}',f'v9_{key}')for key in ARMS[1:]]
    table={(x['scene'],x['method']):x for x in grouped}
    items=[]
    for a,b in cases:
        if not all((sc,k)in table for sc in SCENES for k in [a,b]):continue
        for k in KEYS:
            items.append(paired([table[s,a][k]-table[s,b][k]for s in SCENES],a,b,k))
    save('paired',items)
def records(strict):
    table={};base_keys={}
    allviews=[];evidence=[];gates=[]
    for sc in SCENES:
        names=HISTORY
        ref=base.read_csv(R/sc/'v9_rgb_views.csv')
        ids=[r['view']for r in ref]
        for k in names:
            where=R/sc/(k+'_views.csv')
            if not strict and not where.exists():continue
            rows=base.read_csv(where)
            assert [q['view']for q in rows]==ids and all(q['method']==k and q['scene']==sc for q in rows)
            assert len({q['feature_sha']for q in rows})==1
            assert all(float(q['prior_diff'])<2.e-5 for q in rows)
            if k in ('warm','rgb','safe_rgb'):
                assert rows[0]['feature_sha']==ref[0]['feature_sha']
            if k in ARMS[1:] or k in BUNDLES['safe_four']:
                t=k.split('_')[-1]
                assert rows[0]['feature_sha']==table[sc,'v9_'+t][0]['feature_sha']
            table[sc,k]=rows;allviews+=rows
        for k in ['warm',*ARMS]:
            file=STORE/sc/(k+'.json')
            if not strict and not file.exists():continue
            z=json.loads(file.read_text())
            assert z['steps']==1200 and not set(z['train'])&set(z['held'])and set(z['semantic'])<=set(z['train'])
            if k not in ('warm','rgb'):
                assert len(z['semantic'])==15 and z['semantic_steps']>0 and z['used']>0
            if k!='warm':
                if sc in base_keys:assert z['order_sha']==base_keys[sc]
                base_keys[sc]=z['order_sha']
            evidence.append({k:z[k]for k in ('scene','method','steps','offset','n','feature_sha','ply_sha','parent_sha','order_sha','semantic_steps','peak_mib','reserved_mib','seconds','bytes','active','used','adverse','d_norm2','rgb_norm2')})
        file=STORE/sc/'reliability.json'
        if strict or file.exists():
            z=json.loads(file.read_text());folds=z['folds']
            allval={v for x in folds for v in x['validation']}
            assert not set(map(int,ids))&allval
            assert set(folds[0]['validation'])==set(folds[1]['train'])and set(folds[1]['validation'])==set(folds[0]['train'])
            assert len(allval)==sum(len(x['validation'])for x in folds)
            gates.append({k:v for k,v in z.items()if k!='folds'})
    grouped,overall=summarize(table)
    if strict:
        assert len(allviews)==43*len(HISTORY) and len(evidence)==48 and len(gates)==8
        assert sum(q['used']for q in evidence)>0
        assert all(len({(sc,r['view'])for sc in SCENES for r in table[sc,key]})==43 for key in HISTORY)
    save('views',allviews);save('scenes',grouped);save('summary',overall);save('evidence',evidence);save('reliability',gates)
    contrasts(grouped)
    for r in overall:
        if r['method'] in SEQ+list(BUNDLES):
            print(r['method'],'%.6f %.6f %.6f %+f'%(r['psnr'],r['ssim'],r['edge_f1'],r['vs_v9_rgb_psnr']))
    return overall
def cold(strict):
    stages=('5500','5740','6940','8140','anchor_repeat','protected')
    allviews=[];grouped=[];overall=[];paired_table=[]
    for sc in SCENES:
        where=R/f'cold/{sc}/views.csv'
        if not strict and not where.exists():continue
        rows=base.read_csv(where)
        extra=where.parent/'protected.csv'
        if strict or extra.exists():rows.extend(base.read_csv(extra))
        assert len(set(r['feature_sha']for r in rows))==1
        assert max(float(x['prior_psnr_error'])for x in rows)<2.e-5
        allviews+=rows
        for k in stages:
            static=[x for x in rows if x['step']==k]
            if not static:continue
            grouped.append(dict(scene=sc,step=k,n=len(static),**avg(static)))
    if strict:assert len(allviews)==6*49
    if len(grouped)==48:
        for k in stages:
            subset=[r for r in grouped if r['step']==k]
            overall.append(dict(step=k,scenes=8,n=sum(x['n']for x in subset),**avg(subset)))
            print('cold',k,'%.6f %.6f %.6f'%(overall[-1]['psnr'],overall[-1]['ssim'],overall[-1]['edge_f1']))
        for left,right in [('5740','5500'),('6940','5740'),('8140','6940'),('8140','5500'),('8140','5740'),('protected','8140'),('protected','5500'),('protected','5740'),('anchor_repeat','5740')]:
            for k in KEYS:
                lookup={(x['scene'],x['step']):x[k]for x in grouped}
                paired_table.append(paired([lookup[sc,left]-lookup[sc,right]for sc in SCENES],left,right,k))
    save('cold_views',allviews);save('cold_scenes',grouped);save('cold_summary',overall);save('cold_paired',paired_table)
if __name__=='__main__':
    strict='--strict'in sys.argv
    records(strict);cold(strict)
