"""Separate a change of pixel sample from a change of decoder without changing the held-out metric."""
from fresh14_sample import STORE,OUT,MASKS,TEACHERS,table,csvread,N
import numpy as np
from collections import defaultdict
from statistics import mean
from scipy.ndimage import distance_transform_edt
def sampling():
    # Historical first click, its four perturbations, V13's frozen test pixels and
    # the current ten uniform pixels use exactly the same 43 labeled surfaces and source cameras.
    groups={}
    for rev in ('12','13','14'):
        if rev!='14':
            old=csvread(STORE/f'gsn-v{rev}/metrics/p11_W{rev}_views.csv')
            hist=[r for r in old if r['source']=='True' and r['direction']=='A'and r['size']!='dtu']
            groups[rev,'historical1']=[r for r in hist if r['click']=='0']
            groups[rev,'historical5']=hist
            prior=csvread(STORE/f'gsn-v13/fresh/metrics/fresh13_V{rev}_views.csv')
            groups[rev,'previous5']=[r for r in prior if r['source']=='1'and r['size']!='dtu']
        new=csvread(OUT/f'fresh14_V{rev}_views.csv')
        groups[rev,'independent10']=[r for r in new if r['source']=='1'and r['size']!='dtu']
    pool=defaultdict(list)
    for (rev,draw),group in groups.items():
        count={'historical1':1,'historical5':5,'previous5':5,'independent10':N}[draw]
        assert len(group)==172*count
        for r in group:pool[r['scene'],r['idx'],r['src']].append(r)
    assert len(pool)==43
    for (sc,idx,v),rows in pool.items():
        with np.load(MASKS/f'{sc}_{idx}_{v}.npz')as z:gt=z['gt']
        edt=distance_transform_edt(np.pad(gt,1))[1:-1,1:-1]
        reference=np.sort(edt[gt])
        for r in rows:
            d=edt[int(r['y']),int(r['x'])]
            center=float(np.mean([np.searchsorted(reference,d,side=side)for side in ('left','right')]))/len(reference)
            r['inside']=int(d>0);r['rank']=center
    records=[]
    for tag in ('all','small','large'):
        for te in (*TEACHERS,'all'):
            row=dict(size=tag,teacher=te)
            for (rev,draw),group in groups.items():
                vals=[r for r in group if (r['size']==tag or tag=='all') and (r['teacher']==te or te=='all')]
                row['V'+rev+'_'+draw]=mean(float(r['iou'])for r in vals)
                for name,val in [('n',len(vals)),('inside',sum(r['inside']for r in vals)),('percentile',mean(r['rank']for r in vals))]:
                    key=draw+'_'+name
                    if key in row:assert row[key]==val
                    row[key]=val
            row['new_method_change']=row['V14_independent10']-row['V13_independent10']
            for draw in ('historical1','historical5','previous5'):
                row['sample_change_from_'+draw]=row['V13_independent10']-row['V13_'+draw]
                row['mixed_change_from_'+draw]=row['V14_independent10']-row['V13_'+draw]
                assert abs(row['new_method_change']+row['sample_change_from_'+draw]-row['mixed_change_from_'+draw])<1.e-12
            records.append(row)
    return records
if __name__=='__main__':
    (OUT/'sampling_vs_decoder.csv').write_bytes(table(sampling()))
