"""Post-hoc intervention audit. No fitting, model selection or class labels.
Each pair is the W12 shipped field against the SAME field under one intervention.
IDs represent neuron membership, not surface area. Visibility is assessed separately.
"""
import csv, hashlib, json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import numpy as np

base=Path(__file__).resolve().parents[1]/'metrics'
variants=('W12Same','W12Flat','W12NoSH','W12Near','W12Fixed','W12Posterior','W12Dense')
def read(tag):
    with (base/f'p11_{tag}_views.csv').open(encoding='utf-8-sig') as f:
        src=[r for r in csv.DictReader(f) if r['source']=='True']
    assert len(src)==1608
    groups=defaultdict(list)
    for r in src: groups[r['scene'],r['teacher']].append(r)
    assert len(groups)==32
    return groups
def save(fn,rows):
    with (base/fn).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def checked(key,tag,rows):
    path=base/'p11_ids'/('_'.join((*key,tag)))
    meta=json.loads(path.with_suffix('.json').read_text())
    with np.load(path.with_suffix('.npz'))as z:
        ids,ptr,seeds=z['ids'],z['offsets'],z['seeds']
    assert len(rows)==len(seeds)==len(meta['waves'])==len(ptr)-1
    assert ptr[0]==0 and ptr[-1]==len(ids)
    assert hashlib.sha256(ids).hexdigest()==meta['proof']['result']
    values=[]
    for j,r in enumerate(rows):
        a=ids[ptr[j]:ptr[j+1]]
        assert int(r['picked'])==seeds[j]==a[0] and int(r['n'])==len(a)
        assert r['sha256']==hashlib.sha256(a).hexdigest()
        assert len(a)==meta['waves'][j][-1]
        values.append((a,meta['waves'][j]))
    return values

def partitions(row):
    yield 'all_clicks'
    if row['size']=='dtu':yield row['scene']
    elif row['direction']=='A' and row['click']=='0':
        yield 'main';yield row['size']
def compute():
    inp={t:read(t) for t in ('W12',*variants)}
    group=defaultdict(list)
    detail=[]
    align='scene teacher idx direction click src view x y picked gt_px size'.split()
    for key,rows in inp['W12'].items():
        act=checked(key,'W12',rows)
        for t in variants:
            alt=inp[t][key]
            ids=checked(key,t,alt)
            assert len(alt)==len(rows)
            for r,b,(a,aw),(d,dw) in zip(rows,alt,act,ids):
                assert all(r[k]==b[k] for k in align)
                # Activated neurons can disappear too, since the asynchronous
                # first firing changes later arrival times and membrane decay.
                both=np.intersect1d(a,d,assume_unique=True).size
                equal=len(a)==both==len(d)
                order=np.array_equal(a,d)
                if t=='W12Dense':assert order and dw==aw
                row=dict(comparison=t,**{k:r[k] for k in align},
                    baseline_count=len(d),release_count=len(a),common=both,
                    only_in_release=len(a)-both,only_in_intervention=len(d)-both,
                    identical_membership=int(equal),identical_sequence=int(order),
                    identical_waves=int(aw==dw),set_jaccard=both/(len(a)+len(d)-both),
                    release_minus_alt_pp=100*(float(r['iou'])-float(b['iou'])),
                    fp_change=int(r['fp'])-int(b['fp']),fn_change=int(r['fn'])-int(b['fn']))
                detail.append(row)
                for g in partitions(r):
                    for who in ('mean',r['teacher']):group[t,who,g].append(row)
    assert len(detail)==1608*len(variants)
    summary=[]
    for (tag,t,g),rows in group.items():
        x=[r['release_minus_alt_pp']for r in rows]
        out=dict(comparison=tag,teacher=t,group=g,n=len(rows),delta_pp=mean(x),
            wins=sum(v>0 for v in x),ties=x.count(0),losses=sum(v<0 for v in x),
            mean_abs_pp=mean(map(abs,x)),median_abs_pp=median(map(abs,x)),
            mean_membership_jaccard=mean(r['set_jaccard']for r in rows),
            **{k:sum(r[k] for r in rows)for k in ['identical_membership','identical_sequence','identical_waves','only_in_release','only_in_intervention']})
        summary.append(out)
        if t=='mean'and g=='main':
            print(tag,round(out['delta_pp'],3),*[out[k] for k in ('wins','ties','losses','identical_membership','identical_sequence')],round(out['mean_membership_jaccard'],5))
    save('paired12.csv',summary);save('paired12_clicks.csv',detail)

if __name__=='__main__':compute()
