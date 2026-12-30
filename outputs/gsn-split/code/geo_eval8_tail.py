"""CPU-only complete paired delta distributions for cascade ray perturbations."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
import geo_eval8 as g

A=g.A
PICKS=('repick','support','consensus')
MAIN=('all_queries','all','small','large','five','B','reverse','large_five','horse_large','garden_large',
      'plate','handle','scan24','scan97','all_projections')


def report():
    groups=defaultdict(list)
    samples=[]
    ref={}
    for sc in g.SCENES:ref.update(A.reference(sc))
    ix=g.stat8.indexed(ref)
    for t in g.TEACHERS:
        tag=t+'_cascade';data=defaultdict(list)
        for sc in g.SCENES:
            A.require(g.current(sc,tag,g.signature(sc,tag)),f'missing {sc} {tag}')
            for key,records in g.read_outputs(sc,tag,[]).items():data[key].extend(records)
        for m in PICKS:
            # Same picker across geometries, then change only the picker on a fixed geometry.
            tests=[('transfer',('rgb',m),(t,m))]
            if m!='repick':
                tests.extend([('rgb_vs_winner',('rgb','repick'),('rgb',m)),
                              ('teacher_vs_winner',(t,'repick'),(t,m))])
            for test,left,right in tests:
                a,b=data[left],data[right]
                A.require([A.key(r)for r in a]==[A.key(r)for r in b]==list(ref),'unpaired rays')
                pair=[]
                for r,s in zip(a,b):
                    q0,q1=int(r['used_seed']),int(s['used_seed'])
                    same=q0==q1
                    if same:A.require(r['sha256']==s['sha256'],'non-deterministic click')
                    delta=float(s['iou'])-float(r['iou'])
                    if same and test!='transfer':A.require(delta==0,'changed prediction at same seed')
                    sample=dict(method=tag,mode=m,test=test,**{k:r[k]for k in
                                (*g.eval6.KEYS,'name','size','view','source')},
                                seed0=q0,seed1=q1,flip=int(not same),n0=int(r['n']),n1=int(s['n']),
                                iou0=float(r['iou']),iou1=float(s['iou']),delta=delta,
                                extra_fp=int(s['fp'])-int(r['fp']),extra_fn=int(s['fn'])-int(r['fn']))
                    pair.append(sample)
                    if r['source']=='True':samples.append(sample)
                for group in MAIN:
                    values=[pair[i]for i in ix[group]]
                    groups[tag,m,test,group].extend(values)
                    groups['pooled',m,test,group].extend(values)
    table=[];survival=[]
    for (tag,m,test,group),records in groups.items():
        n=len(records)
        y0=np.array([r['iou0']for r in records]);y1=np.array([r['iou1']for r in records])
        delta=y1-y0
        changed=np.array([r['flip']for r in records],dtype=bool)
        flips={}
        for r in records:
            q=(r['method'],*tuple(r[k]for k in g.eval6.KEYS))
            A.require(flips.setdefault(q,r['flip'])==r['flip'],'changed seed between views')
        keys=dict(method=tag,mode=m,test=test,group=group,n=n)
        out=dict(**keys,queries=len(flips),flip=sum(flips.values()),flip_rate=sum(flips.values())/len(flips),
                 iou0=y0.mean(),iou1=y1.mean(),delta=delta.mean(),mean_abs=np.abs(delta).mean(),
                 downward_mean=np.maximum(-delta,0).mean(),upward_mean=np.maximum(delta,0).mean(),
                 minimum=delta.min(),p01=np.percentile(delta,1),p05=np.percentile(delta,5),
                 median=np.median(delta),p95=np.percentile(delta,95),maximum=delta.max(),
                 **g.stat8.paired_directions(delta))
        for pp in range(1,101):
            loss=delta<=-pp/100+1e-12
            gain=delta>=pp/100-1e-12
            if pp in (1,5,10,20,50):
                out['drop_'+str(pp)+'pp']=int(loss.sum())
                out['gain_'+str(pp)+'pp']=int(gain.sum())
                out['drop_rate_'+str(pp)+'pp']=loss.mean()
                out['flip_drop_'+str(pp)+'pp']=int((loss&changed).sum())
            if group in ('all_queries','all','small','large','five','B','reverse','all_projections'):
                survival.append(dict(**keys,percentage_points=pp,losses=int(loss.sum()),loss_rate=loss.mean(),
                                     gains=int(gain.sum()),gain_rate=gain.mean(),
                                     switched_losses=int((loss&changed).sum())))
        table.append(out)
        if group=='all_queries'and tag=='pooled':
            print(m,test,n,'flip',out['flip'],'IoU0,1',round(100*y0.mean(),3),round(100*y1.mean(),3),
                  'MAE',round(100*out['mean_abs'],3),'loss1/5/10/20/50',
                  *[out['drop_'+str(pp)+'pp']for pp in (1,5,10,20,50)])
    A.require(len(samples)==4*402*7,'incorrect unique prompt count')
    A.save_csv(g.MET/'geo_stability8.csv',table)
    A.save_csv(g.MET/'geo_survival8.csv',survival)
    A.save_csv(g.MET/'geo_events8.csv',samples)


if __name__=='__main__':report()
