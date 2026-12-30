"""Independent audit of frozen values, camera sets, matching optimizer clocks and paired images."""
from tables16 import *
def audit():
    pairs=[];unique=[set()for _ in range(3)];max_error=0.;n_psnr=0
    for sc in SCENES:
        _,_,train,held,_,_=cameras(sc)
        for t in FIELDS:
            tag=job(sc,t)
            full=json.loads((M/f'{tag}_train.json').read_text())
            fixed=json.loads((M/f'{tag}_fixed.json').read_text())
            assert full['source']==fixed['source'] and full['train']==train and full['held']==held
            assert full['steps']==fixed['steps']==480
            for j in (0,1):
                for arm in (full,fixed):
                    folds=arm['validation']['folds']
                    assert folds[j]['fit']==train[j::2] and folds[j]['check']==train[1-j::2]
                    assert not set(folds[j]['fit']+folds[j]['check'])&set(held)
                assert full['validation']['folds'][j]['order_sha']==fixed['validation']['folds'][j]['order_sha']
            for i,k in enumerate(('feature_sha','ply_sha','geometry_sha')):unique[i].add(full['result'][k])
            p=R.parent/f'ply/{sc}/{t}.ply';stem=V/f'ply/{sc}/{t}.ply'
            h,x=ply(stem);hdr,y=ply(p);n=len(x);parent=np.load(p.with_suffix('.parent.npy'))
            assert np.array_equal(parent[:n],np.arange(n))and np.unique(parent[n:]).size==len(y)-n
            assert len(parent)==len(y)==n+n//12 and 0<=parent.min()and parent.max()<n
            assert sha(parent)==full['result']['parent_sha'] and sha(x[parent,61:93])==full['result']['feature_sha']
            assert np.array_equal(y[:,61:],x[parent,61:])and np.array_equal(y[:,9:54],x[parent,9:54])
            archive=read(BASE/f'metrics/{tag}_rgb.csv')+read(M/f'{tag}_rgb.csv')
            old={(r['stage'],r['view']):r for r in archive};diff=[]
            for r in read(M/f'{tag}_rerender.csv'):
                if r['stage']not in ('U14','D15','Split16','U16'):continue
                ref=old[r['stage'],r['view']]
                diff.extend(abs(float(ref[k])-float(r[k]))for k in METRICS)
                n_psnr+=1
            assert len(diff)==4*(len(held)+len(train))*len(METRICS)
            max_error=max(max_error,max(diff))
            pairs.append(dict(scene=sc,teacher=t,n=n,n_final=len(y),changed_semantic_rows=0,held_views=len(held),
                              same_orders=True,rerender_error_max=max(diff)))
    assert all(len(s)==32 for s in unique)
    assert max_error<1.e-4
    rows=read(M/'views.csv')
    assert len({(r['scene'],r['teacher'],r['stage'],r['view'])for r in rows})==len(rows)
    assert all(np.isfinite(float(row[k]))for row in rows for k in METRICS)
    assert len(rows)==n_psnr//4*len(STAGES)
    for name in SCENES+['summary','optics']:
        with Image.open(Z/f'images/{name}.png')as im:im.verify()
    dump(M/'audit.csv',pairs)
    doc=dict(groups=len(pairs),inherited_features_checked=sum(p['n_final']for p in pairs),unique_features=len(unique[0]),
             train_test_overlap=0,rerender_checks=n_psnr,worst_absolute_error=max_error,paired_measurements=len(rows))
    (M/'audit.json').write_text(json.dumps(doc,indent=1))
    print(doc)
if __name__=='__main__':audit()
