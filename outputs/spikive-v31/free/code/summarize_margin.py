"""Pure post-hoc accounting. Link scores by physical order and packed-bit hash only, never train."""
from pathlib import Path
import pandas as pd,numpy as np
U=Path(__file__).resolve().parents[1];Q=U/'qa'
d=pd.read_csv(Q/'margin.csv')
events=pd.read_csv(Q/'events_by_click.csv')
reports=[]
for key,rel in [('predictions',''),('extra','extra'),('reserve','reserve')]:
    source=U.parent/'judge'/rel/'old-only/points.csv'
    scores=pd.read_csv(source,usecols=['arm','scene','mode','i','seed','size','member','iou','precision','recall','views'])
    x=d[d.group==key].copy()
    for arm,flag,label in [('V31Old','V31','new'),('V30Observed','V30Observed','old'),('OldNoScale','NoScale','without_scale'),
                           ('OldNoGain','NoGain','without_gain'),('OldNoLaunch','NoLaunch','without_first'),('OldRefreshed','Refreshed','refresh')]:
        score=scores[(scores.arm==arm)&(scores['mode']=='cross')].copy()
        left=events[(events.group==key)&(events.method==flag)][['scene','q','seed','packed']]
        score=score.rename(columns={'i':'q'}).merge(left,on=['scene','q','seed'],validate='one_to_one')
        assert (score['member']==score['packed']).all()and len(score)==len(x)
        cols=['scene','q','seed','iou','recall','precision']
        if label=='new':cols+=['size','views']
        score=score[cols].rename(columns={k:label+'_'+k for k in ['iou','recall','precision']})
        x=x.merge(score,on=['scene','q','seed'],validate='one_to_one')
    reports.append(x)
x=pd.concat(reports)
for k in ['iou','recall','precision']:x['change_'+k]=x['new_'+k]-x['old_'+k]
assert (x.untouched+x.capped+x.weak==x.lost).all()
assert ((x.lost+x.overlap==x.before)&(x.gained+x.overlap==x.after)).all()
assert (x.would_pass_at_prior_tick+x.fail_at_prior_tick==x.lost).all()
x.to_csv(Q/'margin_scored.csv',index=False)
counts=['before','after','lost','gained','untouched','capped','weak','no_common','impossible','fail_at_prior_tick','would_pass_at_prior_tick']
fields=[k for k in x.columns if k.startswith(('rescue_','delta_'))]
quality=[k for k in x.columns if k.endswith(('_recall','_precision','_iou'))]
summary=[]
for group in ['predictions','extra','reserve']:
    base=x[x.group==group]
    for name,z in [('all',base),('loss',base[base.change_recall<0]),('gain',base[base.change_recall>0]),('large',base[base['size']=='large']),
                   ('medium',base[base['size']=='medium']),('small',base[base['size']=='small'])]:
        if not len(z):continue
        row=dict(group=group,subset=name,points=len(z),scenes=z.scene.nunique(),views=z.views.sum())
        row.update({k:int(z[k].sum())for k in counts})
        row.update({k:z[k].sum()/max(1,z.lost.sum())for k in fields})
        row.update(z.groupby('scene')[quality].mean().mean().to_dict())
        row['point_with_lost']=int((z.lost>0).sum())
        valid=z[z.lost>0]
        for k in ['untouched','capped','weak','would_pass_at_prior_tick']:
            row['point_'+k]=(valid[k]/valid.lost).groupby(valid.scene).mean().mean()
        row['lower_scale_count']=int((z.context1<z.context0).sum())
        row['lower_first_count']=int((z.first1<z.first0).sum())
        row['higher_first_count']=int((z.first1>z.first0).sum())
        summary.append(row)
out=pd.DataFrame(summary);out.to_csv(Q/'margin_summary.csv',index=False)
vals=['change_iou','change_recall','new_recall','old_recall','without_scale_recall','refresh_recall','without_gain_recall']
z=x[x.group=='predictions']
scene=z.groupby('scene')[vals].mean()
scene=scene.join(z.groupby('scene')[counts].sum())
for k in fields:scene[k]=z.groupby('scene')[k].sum()/scene.lost.clip(lower=1)
scene.to_csv(Q/'margin_scenes.csv')
print(out[(out.group=='predictions')&out.subset.isin(['all','loss','large','small'])][['subset','points']+counts].to_string(index=False))
print(out[(out.group=='predictions')&out.subset.isin(['all','loss','large','small'])][['subset']+fields].round(4).to_string(index=False))
print(scene[vals].round(3).sort_values('change_recall').head(8).to_string())

