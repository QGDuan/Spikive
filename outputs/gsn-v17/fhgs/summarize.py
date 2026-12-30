"""Macro-average directions within a branch, then teachers and scenes equally."""
from pathlib import Path
import csv, json, math, hashlib,sys
import numpy as np
M=Path(__file__).resolve().parent/'metrics'
names=['plain','legacy','units','peer','sigmoid','rational','power','sh3']
teachers=['sam1','sam2','dinov3','radio']
scenes='scan97 scan24 room bonsai lounge horse garden truck'.split()
def read(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def mean(g,key):return float(np.mean([float(x[key])for x in g]))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summarize(section):
    train=section=='views'
    keys=['pixel_cos','detail_cos','pixel_coverage']+(['gaussian_cos','gaussian_coverage','effective_views']if train else [])
    fields=[];views=0
    for sc in scenes:
        for t in teachers:
            p=M/section/f'{sc}_{t}.csv';rows=read(p)
            n=15 if train else 4 if sc=='scan97'else 2
            assert len(rows)==n*len(names)
            meta=json.loads((M/f'views/{sc}_{t}.json').read_text())
            if train:assert meta['sha']==digest(p)
            assert all((r['scene'],r['teacher'])==(sc,t)for r in rows)
            vset={int(x['view'])for x in rows}
            assert len(vset)==n
            assert vset==set(meta['source']) if train else vset.isdisjoint(meta['source'])
            views+=len(vset)
            for v in vset:
                batch=[r for r in rows if int(r['view'])==v]
                assert sorted(r['mode']for r in batch)==sorted(names)
                assert len({r['alpha']for r in batch})==len({r['rgb']for r in batch})==1
            for method in names:
                parts=[r for r in rows if r['mode']==method]
                x=dict(scene=sc,teacher=t,mode=method,cameras=n)
                x.update({k:mean(parts,k)for k in keys})
                fields.append(x)
    assert len(fields)==256 and views==(480 if train else 72)
    save(M/f'{section}_branches.csv',fields)
    summary=[]
    chosen=['all',*teachers,*scenes]
    for group in chosen:
        rows=[x for x in fields if group in ('all',x['teacher'],x['scene'])]
        for method in names:
            a=[x for x in rows if x['mode']==method]
            b=[x for x in rows if x['mode']=='legacy']
            delta=[u['pixel_cos']-v['pixel_cos']for u,v in zip(a,b)]
            assert all((u['scene'],u['teacher'])==(v['scene'],v['teacher'])for u,v in zip(a,b))
            k=['pixel_cos','detail_cos']
            summary.append(dict(group=group,mode=method,branches=len(a),cameras=sum(r['cameras']for r in a),
                **{q:mean(a,q)for q in keys},wins=sum(z>0 for z in delta),min_delta=min(delta),max_delta=max(delta),
                **{q+'_delta':mean(a,q)-mean(b,q)for q in k}))
    save(M/f'{section}_summary.csv',summary)
    for x in summary:
        if x['group']=='all' or (x['mode']=='sh3' and x['group']in teachers):
            print(section,x['group'],x['mode'],x['wins'],*(f'{x[q]:.6f}'for q in keys+['pixel_cos_delta']))
    by={(r['group'],r['mode']):r for r in summary}
    rng=np.random.default_rng(17)
    sel=rng.integers(0,len(scenes),size=(20000,len(scenes)))
    intervals=[]
    for key in ('pixel_cos','detail_cos'):
        for mode in names:
            delta=np.array([by[g,mode][key]-by[g,'legacy'][key]for g in scenes])
            lo,hi=np.percentile(delta[sel].mean(1),[2.5,97.5])
            intervals.append(dict(mode=mode,metric=key,delta=delta.mean(),boot_low=float(lo),boot_high=float(hi),
               scene_min=min(delta),scene_max=max(delta),positive_scenes=int((delta>0).sum())))
    save(M/f'{section}_intervals.csv',intervals)
    return fields
def curves():
    x=np.linspace(-1,1,2001)
    c=.85;g=math.log(.5)/math.log((1+c)/2)
    y={'agreement':np.exp(x-1),'sigmoid':1/(1+np.exp(-100*(x-c))),'rational':1/(1+(1-x)/(1-c)),
       'power':((1+x)/2)**g,'sh3_direction':((1+x)/2)**3}
    save(M/'curves.csv',[dict(cosine=a,**{k:v[i]for k,v in y.items()})for i,a in enumerate(x)])
if __name__=='__main__':
    curves()
    summarize('views')
    if '--train'not in sys.argv:summarize('old')
