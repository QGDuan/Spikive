"""Exact fixed-decoder IoU accounting for a paired densification experiment.

The values are a symmetric finite-difference decomposition of the score. They
do not assign causal responsibility to individual pieces of the model.
"""
from collections import defaultdict
from statistics import fmean


def same_rows(rows,scene,arm):
    result={}
    for r in rows:
        if r['method']!='same':continue
        assert r['arm']==arm and r['scene']==scene
        key=(r['direction'],int(r['idx']),int(r['click']),int(r['view']))
        assert key not in result
        assert (r['source']=='True')==(r['src']==r['view'])
        result[key]=r
    assert result
    return result


def score_variables(r):
    gt,fp,fn=(int(r[k]) for k in ('gt_px','fp','fn'))
    assert gt>0 and fp>=0 and gt>=fn>=0
    assert int(r['px'])==gt-fn+fp
    covered=float(r['coverage'])*gt
    assert abs(covered-round(covered))<1.e-5
    # Rays with alpha < .5 cannot reach the decision threshold using a subset
    # of nonnegative splats. Count them once rather than as a decoding error.
    empty=gt-round(covered)
    assert 0<=empty<=fn,(empty,fn)
    u=empty/gt
    v=(fn-empty)/gt
    h=gt/(gt+fp)
    recall=1.-u-v
    iou=recall*h
    assert abs(float(r['iou'])-iou)<1.e-10
    return iou,u,v,h,recall


def decompose(x,y):
    for k in ('src','x','y','source','name','size','gt_px','step'):
        assert x[k]==y[k],(k,x[k],y[k])
    a,u,v,h,r=score_variables(x)
    b,U,V,H,R=score_variables(y)
    cover=(u-U)*.5*(h+H)
    signal=(v-V)*.5*(h+H)
    spill=(H-h)*.5*(r+R)
    assert abs(cover+signal+spill-(b-a))<1.e-10
    return dict(iou_control=a,iou_guided=b,delta_iou=b-a,
                coverage_effect=cover,signal_effect=signal,spill_effect=spill,
                uncovered_control=u,uncovered_guided=U,
                covered_miss_control=v,covered_miss_guided=V,
                spill_penalty_control=1.-h,spill_penalty_guided=1.-H)


def summary(scene,scope,size,items):
    assert items
    out=dict(scene=scene,method='same',scope=scope,size=size,n=len(items))
    out.update({k:fmean(v[k] for v in items) for k in items[0]})
    assert abs(out['delta_iou']-sum(out[k] for k in
               ('coverage_effect','signal_effect','spill_effect')))<1.e-10
    return out


def compare(folder,pairs,reader):
    strata=defaultdict(list)
    paired=[]
    for p in pairs:
        sc=p['scene']
        paths={a:folder/f'results_{a}_{sc}.csv' for a in ('control','guided')}
        if not all(f.is_file() for f in paths.values()):continue
        src,tar=(same_rows(reader(f),sc,arm) for arm,f in paths.items())
        assert src.keys()==tar.keys()
        archived=folder/f'results_old_{sc}.csv'
        original=same_rows(reader(archived),sc,'old') if archived.is_file() else None
        if original is not None:assert src.keys()==original.keys()
        for key,x in src.items():
            y=tar[key]
            if original is not None:
                for col in ('src','x','y','source','name','size','gt_px'):
                    assert x[col]==original[key][col],(sc,key,col)
            assert int(x['n_gs'])==p['control_final_n']
            assert int(y['n_gs'])==p['guided_final_n']
            assert int(x['step'])==p['step']
            values=decompose(x,y)
            shared=int(x['view']) in p['overlap_evidence']
            scopes=['all','source' if x['source']=='True' else 'cross']
            if not shared:
                scopes.append('disjoint')
                if x['source']!='True':scopes.append('cross_disjoint')
            # Aggregated camera metadata only. No names or user image paths.
            paired.append(dict(scene=sc,direction=key[0],idx=key[1],click=key[2],
                               view=key[3],shared_evidence=int(shared),**values))
            for scope in scopes:
                for name in (sc,'all'):
                    for size in ('all',x['size']):
                        strata[name,scope,size].append(values)
    rows=[summary(*key,v) for key,v in strata.items()]
    return rows,paired
