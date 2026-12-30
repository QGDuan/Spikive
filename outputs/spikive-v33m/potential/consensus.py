"""Within training prompts, separate one-view, unanimous and disputed support."""
from recompute import *
rows=[]
for row in sorted((M/'runtime').glob('*.json')):
    s=row.stem
    with np.load(D/f'prefix/{s}.npz',allow_pickle=False)as z:r=dict(z)
    with np.load(D/f'labels/{s}.npz',allow_pickle=False)as z:
        den=z['den'][r['source_index'],r['idx']]
        y=z['yes'][r['source_index'],3,r['idx']]/den.clip(min=1)
    groups={'single':(den==1),'unanimous':(den>1)&((y==0)|(y==1)),'mixed':(den>1)&(y>0)&(y<1)}
    assert np.all(sum(a.astype('i4') for a in groups.values())==(den>0))
    for key in arms:
        m=read(row)['models'][key]
        tab=currents(m,r)['middle']
        for condition,keep in groups.items():
            complete=float(y[keep].sum())>0 and float((1-y[keep]).sum())>0
            item=dict(scene=s,model=key,consensus=condition,n=int(keep.sum()),both=int(complete))
            if complete:
                u=tab['voltage'][keep];t=y[keep]
                fn,fp,ce=rates(u,t)
                item.update(fn=fn,fp=fp,ce=ce,auc=auc(t,u),oracle=auc(t,t),auc_threshold=auc(t,tab['threshold'][keep]),
                  auc_charge=auc(t,tab['charge'][keep]),frac=float(t.mean()),views=float(den[keep].mean()))
            rows.append(item)
r=[p for p in rows if p['both']]
out=avg(r,('model','consensus'))
for rec in out:
    total=sum(p['n']for p in rows if p['model']==rec['model'] and p['consensus']==rec['consensus'])
    rec.update(total=total)
    if rec['model']in('V33','V33M'):print(rec['model'],rec['consensus'],rec['n_scenes'],total,*[round(rec[k],5)for k in ('auc','fn','fp','ce','frac','views')])
r.sort(key=lambda v:(v['scene'],v['model'],v['consensus']))
save('consensus.csv',r);save('consensus-macro.csv',out)

