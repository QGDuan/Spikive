"""Compare contact visibility before and after changing graph reach. All averages are angle -> query -> scene."""
from inputs import *
import pandas as pd
modes=['cover','edge','stride']
x=pd.concat([pd.read_csv(HERE/f'reach/{s}/projections.csv')for s in names],ignore_index=True)
z=pd.concat([pd.read_csv(HERE/f'reach/{s}/points.csv')for s in names],ignore_index=True)
def write(d,k):d.to_csv(MET/f'{k}.csv',index=False,encoding='utf-8-sig')
assert len(x)==134*3 and len(z)==59*3 and not x.duplicated(['scene','q','view','mode']).any()
assert ((x.tp+x.absent+x.weak+x.denied)==x.ref).all()
keys=['iou','precision','recall','absent_rate','weak_rate','denied_rate','contact_ceiling']
merged=x.groupby(['scene','mode','size','q','name'],as_index=False)[keys].mean().merge(z,on=['scene','mode','q'],validate='one_to_one')
a=pd.read_csv(HERE.parent/'paired/metrics/matched_points.csv').rename(columns={'scene':'orig','extension':'scene','normalized_seed_status':'fit_status','v35_iou':'fit_iou'})[['scene','q','fit_status','fit_iou','core_iou','active_iou']]
d=merged.merge(a,on=['scene','q'],validate='many_to_one')
assert len(d)==177
write(x,'visibility_all');write(d,'visibility_points')
allkeys=keys+['selected','contacts','senders','same','cross','terminal','blocked','wait','rounds','incoming','fit_iou','core_iou','active_iou']
metrics=[];deltas=[]
for subset,h in [('all',d),*d.groupby('size'),*d.groupby('fit_status'),*d.groupby('scene')]:
 values={}
 for mode in modes:
  table=h[h['mode']==mode].groupby('scene')[allkeys].mean();values[mode]=table
  r=table.mean()
  assert np.isclose(r.recall+r.absent_rate+r.weak_rate+r.denied_rate,1.)
  metrics.append(dict(subset=subset,mode=mode,scenes=len(table),points=len(h)//3,**r.to_dict()))
 for prior,nxt in [('cover','edge'),('cover','stride'),('edge','stride')]:
  diff=values[nxt]-values[prior]
  l=diff.iou.values
  lo,hi=np.quantile(np.random.default_rng(34051).choice(l,(10000,len(l))).mean(1),[.025,.975])
  pivot=h.pivot_table(index=['scene','q'],columns='mode',values='iou')
  change=pivot[nxt]-pivot[prior]
  deltas.append(dict(subset=subset,prior=prior,nxt=nxt,low=lo,high=hi,improved=int((change>1.e-12).sum()),declined=int((change< -1.e-12).sum()),**diff.mean().to_dict()))
summary=pd.DataFrame(metrics);df=pd.DataFrame(deltas)
write(summary,'visibility_summary');write(df,'visibility_changes')
for where,method in [(MET,'stride'),(HERE.parent/'pairedCover/metrics','cover')]:
 baseline=pd.read_csv(where/'matched_summary.csv').query('subset=="registered"').iloc[0]
 base=summary.query('subset=="all"and mode==@method').iloc[0]
 assert abs(baseline.v35_iou-base.iou)<1e-12 and abs(baseline.v35_precision-base.precision)<1.e-12 and abs(baseline.v35_recall-base.recall)<1.e-12
print(summary[['subset','mode','points',*keys,'selected','contacts']].iloc[:9].round(4).to_string(index=False))
print(df.iloc[:3,:11].round(4).to_string(index=False))
print(d[(d.fit_status=='zero_feature')|((d.scene=='Truck')&d.q.isin([5,6]))][['scene','q','mode','selected','contacts',*keys]].round(4).sort_values(['scene','q','mode']).to_string(index=False))
