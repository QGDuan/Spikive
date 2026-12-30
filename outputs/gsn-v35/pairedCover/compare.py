"""Secondary comparisons. Preserve V34 target -> source -> scene weighting."""
from inputs import *
import pandas as pd
A=HERE.parent/'paired/metrics'
tab=pd.read_csv(MET/'matched_transfers.csv');old=pd.read_csv(A/'matched_transfers.csv')
ix=['scene','extension','q','view','name','size','x','y','src','ref_sha','seed_35','core_sha','active_sha']
p=tab.merge(old[ix+['v35_iou','v35_precision','v35_recall','normalized_seed_status','members_35']],on=ix,validate='one_to_one',suffixes=['_cover','_fit'])
assert len(p)==134
keys=['core_iou','active_iou','v35_iou_fit','v35_iou_cover','active_recall','v35_recall_fit','v35_recall_cover','active_precision','v35_precision_fit','v35_precision_cover']
g=p.groupby(['scene','extension','q','size','name','normalized_seed_status_fit','normalized_seed_status_cover','members_35_fit','members_35_cover'],as_index=False)[keys].mean()
g['gain_cover_over_fit']=g.v35_iou_cover-g.v35_iou_fit;g['cover_minus_active']=g.v35_iou_cover-g.active_iou
g.to_csv(MET/'compared_points.csv',index=False,encoding='utf-8-sig')
assert len(g)==59
def calc(s,x):
 y=x.groupby('scene')[keys+['gain_cover_over_fit','cover_minus_active']].mean()
 delta=np.random.default_rng(34051).choice(y.gain_cover_over_fit.values,(10000,len(y))).mean(1)
 lo,hi=np.quantile(delta,[.025,.975])
 return dict(subset=s,maps=len(y),points=len(x),**y.mean().to_dict(),delta_fit_low=lo,delta_fit_high=hi,win=int((x.gain_cover_over_fit>1.e-12).sum()),tie=int((x.gain_cover_over_fit.abs()<=1.e-12).sum()))
scores=pd.DataFrame([calc(s,x)for s,x in [('registered',g),*g.groupby('size'),*g.groupby('normalized_seed_status_fit'),*g.groupby('scene')]])
scores.to_csv(MET/'compared.csv',index=False,encoding='utf-8-sig')
print(scores[['subset','points','core_iou','active_iou','v35_iou_fit','v35_iou_cover','gain_cover_over_fit','delta_fit_low','delta_fit_high','win','tie']].round(4).to_string(index=False))
print(g[(g.normalized_seed_status_fit!='propagated')|((g.scene=='truck')&(g['size']=='large'))][['scene','q','name','members_35_fit','members_35_cover','active_iou','v35_iou_fit','v35_iou_cover','active_recall','v35_recall_cover']].round(4).to_string(index=False))
