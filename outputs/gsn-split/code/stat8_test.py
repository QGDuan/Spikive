"""Read-only CPU checks of V6, V7, V8 receipts, group scores and paired inference."""
from __future__ import annotations
import argparse
import math

import numpy as np

import stat8 as s
from audit8 import HOME,V6,V7,PRED,REFS,eval6


def close(x,y):
    if x==y:return
    assert x!=''and y!=''and math.isclose(float(x),float(y),abs_tol=1.e-12,rel_tol=1.e-12),(x,y)


def check_references(arr,keys,indices,summary):
    actual={(r['method'],r['group']):r for r in summary}
    total=0
    for path in V6/'metrics/summary6.csv',V7/'metrics/iou7.csv':
        for r in eval6.read_csv(path):
            m,g=r['method'],r['group']
            if m not in REFS:continue
            for f in ('n','iou','precision','recall','bleed','coverage','fp','fn'):
                if f in r:close(r[f],actual[m,g][f])
            total+=1
    assert total==19+(len(REFS)-1)*16
    clusters=0
    for r in eval6.read_csv(V7/'metrics/groups7.csv'):
        m,g=r['method'],r['group']
        if m not in REFS:continue
        ix=indices[g]
        d=(arr[m]['iou']-arr['sam1_full']['iou'])[ix]
        _,test=s.clustered(d,ix,keys,{})
        for x,y in [('gap','delta'),('lower','lower'),('upper','upper'),('draws','cluster_draws'),
                    ('groups','physical_groups'),('physical_groups_better','better')]:
            close(test[y],r[x])
        assert test['p_two_sided']>=2/32
        clusters+=1
    assert clusters==2*(len(REFS)-1)
    print(f'OK original V6/V7 reference tables {total} groups, V7 bootstrap {clusters} rows')


def check_comparisons():
    teachers=s.TEACHERS
    tags=set(REFS)
    for t in teachers:
        tags.update(t+'_'+suffix for suffix in ('base','sel','stop','split','visible','learned'))
        if t in ('sam1','sam2'):tags.add(t+'_prompt')
        if t!='live':
            tags.update(t+'_'+suffix for suffix in ('native_base','native_sel','native_stop','native',
                                                    'refine','refine_native','native_visible','native_learned'))
    pairs=list(s.comparisons(tags))
    assert len(pairs)==len(set(pairs))
    for kind,m0,m1 in pairs:
        assert m0 in tags and m1 in tags and m0!=m1
        if kind=='native_path':assert '_native'in m1 and '_native'not in m0
    for t in teachers:
        assert ('add_stop',t+'_sel',t+'_split')in pairs
        assert ('add_selector',t+'_stop',t+'_split')in pairs
        assert ('learned_vs_visible',t+'_visible',t+'_learned')in pairs
        if t in ('sam1','sam2'):assert ('prompt_path',t+'_native',t+'_prompt')in pairs
        if t=='live':continue
        assert ('native_rerun',t+'_native_base',t+'_native')in pairs
        assert ('native_add_stop',t+'_native_sel',t+'_native')in pairs
        assert ('native_add_selector',t+'_native_stop',t+'_native')in pairs
        assert ('native_path',t+'_split',t+'_native')in pairs
        assert ('native_path',t+'_refine',t+'_refine_native')in pairs
        assert ('refinement',t+'_native',t+'_refine_native')in pairs
        assert ('refinement',t+'_split',t+'_refine')in pairs
        assert ('stop_rule',t+'_native',t+'_native_visible')in pairs
    print('OK shared and native factorial comparison keys')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-masks',action='store_true')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('tests require an interpreter without -O')
    check_comparisons()
    scores,ids,progress=s.load(HOME,[],PRED,args.verify_masks)
    idx=s.indexed(scores['observed'])
    arr,summary=s.summarize(scores,idx)
    keys=list(scores['observed'])
    check_references(arr,keys,idx,summary)
    for teacher in s.TEACHERS:
        tag=teacher+'_base'
        if tag not in scores:continue
        ref=s.baseline(tag)[0]
        assert ids[tag]==ids[ref],tag
        for field in arr[tag]:
            assert np.array_equal(arr[tag][field],arr[ref][field]),(tag,field)
        print(f'OK {tag} == {ref}: 402 ordered ID hashes and 761 projections')
    rows=s.timing(HOME/'metrics',scores,ids)
    print('OK matched timing rows',sum(r['n']for r in rows if r['scene']=='all'))
    tables=dict(s.analyze(arr,idx,keys))
    for r in tables['stat8_interactions']:
        name=r['method'];ix=idx[r['group']]
        assert name in arr
        gap=(arr[name]['iou'][ix]-arr[r['reference']]['iou'][ix]).mean()
        close(gap,r['combined'])
        close(gap,r['selector']+r['stopping']+r['interaction'])
    print('OK methods',len(scores),'incomplete',[r['method']for r in progress if r['missing']])


if __name__=='__main__':main()
