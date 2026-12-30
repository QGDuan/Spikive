"""Exact algebraic decomposition by false positive/negative location at a fixed query.

For symmetric contributions, average recall before/after and average the two
area discount factors. A decrease in false positives changes the discount via
dQ = -(dFP / target size) * Q_after * Q_before. Identical math applies to the
narrower target and prediction sets used by Boundary IoU.
"""
from fresh14_ablate import variants
from fresh14_report import *
from edge14_report import edge_groups
from statistics import mean
import sys
def prep(rev,old,ranks):
    data,_=read_scores(rev)
    edge=csvread(OUT/f'edge_V{rev}.csv')
    assert len(data)==len(edge)
    output={}
    for r,z in zip(data,edge):
        assert all(r[k]==z[k] for k in ('revision','scene','teacher','idx','src','draw','view','mask_sha'))
        r['archive_seed']=int((r['scene'],int(r['picked'])) in old)
        r['rank']=ranks[r['scene'],r['idx'],r['draw']][1]
        r.update({k:int(z[k])for k in ('inner_pixels','band_hit','band_fn','band_fp','inner_fn','core_fn','outer_fp','far_fp')})
        r['buried']=r['band_fn']-r['inner_fn']
        assert r['buried']>=0
        output[key(r)]=r
    return output

def factors(a,b,band):
    target='inner_pixels' if band else 'gt_px'
    neg=('inner_fn','buried') if band else ('inner_fn','core_fn')
    pos=('band_fp',) if band else ('outer_fp','far_fp')
    metric='boundary_iou' if band else 'iou'
    prefix='b_' if band else 'a_'
    n=int(a[target]);assert n==int(b[target]) and n>0
    ra,rb=[1-sum(r[k]for k in neg)/n for r in (a,b)]
    qa,qb=[n/(n+sum(r[k]for k in pos)) for r in (a,b)]
    assert abs(ra*qa-float(a[metric]))<1e-12 and abs(rb*qb-float(b[metric]))<1e-12
    parts={prefix+k:(a[k]-b[k])*(qa+qb)/(2*n)for k in neg}
    parts.update({prefix+k:(a[k]-b[k])*(ra+rb)*qa*qb/(2*n)for k in pos})
    total=float(b[metric])-float(a[metric])
    assert abs(sum(parts.values())-total)<1e-12
    return {prefix+'delta':total,**parts}
def compare(before,after,data):
    A=data[before];B=data[after];assert A.keys()==B.keys()
    groups=defaultdict(list);objects=defaultdict(list)
    for k,a in A.items():
        b=B[k]
        contrib={**factors(a,b,False),**factors(a,b,True)}
        assert all(a[f]==b[f]for f in ('picked','target','gt_px','size','view','inner_pixels'))
        for t in ('all',a['teacher']):
            for g in edge_groups(a):groups[t,g].append(contrib)
            if a['source']=='1':objects[a['scene'],a['idx'],a['target'],a['size'],t].append(contrib)
    def avg(records):
        out={'before':'V'+before,'after':'V'+after,'n':len(records)}
        for k in records[0]:out[k]=float(np.mean([r[k]for r in records]))
        for prefix in ('a_','b_'):
            assert abs(sum(x for k,x in out.items() if k.startswith(prefix) and k!=prefix+'delta')-out[prefix+'delta'])<1e-12
        return out
    return ([dict(teacher=t,group=g,**avg(rows))for (t,g),rows in groups.items()],
            [dict(teacher=t,scene=sc,idx=idx,target=name,size=s,**avg(rows))for (sc,idx,name,s,t),rows in objects.items()])

def run(arms):
    ranks=distance_ranks();old=historical_seeds()
    data={arm:prep(arm,old,ranks)for arm in arms}
    result=[];items=[]
    for pair in [('12','13')]+[(a,'14')for a in arms if a!='14' and '14'in arms]:
        groups,objects=compare(*pair,data)
        result.extend(groups);items.extend(objects)
    return {'edge_effects.csv':result,'edge_effects_targets.csv':items}
if __name__=='__main__':
    dry='--dry'in sys.argv
    for name,results in run(('12','13')if dry else variants()).items():
        if '--check'in sys.argv:assert table(results)==(OUT/name).read_bytes()
        elif not dry:(OUT/name).write_bytes(table(results))
        print('Error contributions verified',name,len(results))
