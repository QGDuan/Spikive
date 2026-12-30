"""Visibility diagnostics and leakage onto labeled neighboring DTU objects only."""
import sys
from fresh14_ablate import variants
from fresh14_report import *
from edge14_report import edge_groups
from functools import lru_cache
@lru_cache(None)
def neg_pixels(sc,idx,v):
    with np.load(MASKS/f'{sc}_{idx}_{v}.npz') as z:
        negative=z['negative'];g=z['gt']
        assert not np.any(g&negative) and np.any(negative)
        return int(negative.sum())
def report(arms):
    result=[]
    old=historical_seeds();ranks=distance_ranks()
    for rev in arms:
        data,_=read_scores(rev)
        groups=defaultdict(list)
        for r in data:
            r['rank']=ranks[r['scene'],r['idx'],r['draw']][1]
            r['archive_seed']=int((r['scene'],int(r['picked']))in old)
            if r['size']=='dtu':
                bleed=int(r['bleed']);n=neg_pixels(r['scene'],r['idx'],r['view'])
                assert 0<=bleed<=min(n,int(r['fp']))
                r.update(negative_fraction=bleed/n,negative_over_target=bleed/int(r['gt_px']),any_negative=int(bleed>0))
            else:assert r['bleed']==''
            for t in ('all',r['teacher']):
                for g in edge_groups(r):groups[g,t].append(r)
        for (g,t),records in groups.items():
            avg=lambda key:float(np.mean([float(r[key])for r in records]))
            neg=[r for r in records if r['size']=='dtu']
            cov=avg('coverage');rec=avg('recall')
            result.append(dict(arm='V'+rev,group=g,teacher=t,n=len(records),n_neg=len(neg),alpha_covered=cov,
                     recall=rec,coverage_minus_recall=cov-rec,
                     **{k:float(np.mean([r[k]for r in neg])) if neg else '' for k in ('negative_fraction','negative_over_target','any_negative')}))
    assert len(result)==120*len(arms)
    return result
if __name__=='__main__':
    dry='--dry'in sys.argv
    out=OUT/'edge_visibility.csv'
    records=report(('12','13')if dry else variants())
    if '--check'in sys.argv:assert table(records)==out.read_bytes()
    elif not dry:out.write_bytes(table(records))
    print('Visibility diagnostics verified',len(records))
