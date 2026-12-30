"""One scheduled checkpoint per cohort. Pair OLD and NEW endpoints on each scene, keep every negative."""
from pathlib import Path
import json,numpy as np,pandas as pd
M=Path(__file__).resolve().parents[1]/'metrics'
Z=M.parents[1]
d=json.loads((Z/'extended/metrics/maps.json').read_bytes());group={k:r['group'] for k,r in d.items()}
r=pd.read_csv(M/'render_by_scene.csv')
q=pd.read_csv(M/'compare_by_scene.csv').merge(r[['checkpoint','ticks']].drop_duplicates(),on='checkpoint',validate='m:1')
s=pd.read_csv(M/'compare_total.csv')
def save(df,key):df.to_csv(M/(key+'.csv'),index=False,encoding='utf-8-sig')
a=r[(r.ticks.isin([3536,5500,8000]))].copy()
cols=['scene','ticks','old_psnr','psnr','old_ssim','ssim','old_coverage','coverage','delta_psnr']
x=a[cols].merge(q,on=['scene','ticks'],validate='1:m')
x['group']=x.scene.map(group)
x['rgb_up']=x.delta_psnr>0;x['iou_up']=x.delta_iou>0
assert len(x)==20*3*2*2
save(x,'scene_impact')
agg=x.groupby(['ticks','method','mode','group']).agg({k:'mean'for k in ['old_psnr','psnr','old_ssim','ssim','old_iou','iou','old_recall','recall','delta_iou']}|dict(scene='size',points='sum',views='sum',rgb_up='sum',iou_up='sum')).reset_index()
save(agg,'datasets')
print(agg.query("ticks==8000 and mode=='repick'")[['group','scene','points','views','method','old_psnr','psnr','old_ssim','ssim','old_iou','iou','rgb_up','iou_up']].round(4).to_string(index=False))
rng=np.random.default_rng(29131)
o=[]
for (method,mode),dt in x.groupby(['method','mode']):
    t=dt.set_index(['scene','ticks']).sort_index()
    for lo,hi in [(2000,3536),(2000,8000),(3536,8000),(5500,8000)]:
        one=t.xs(hi,level='ticks').copy()
        prev=t.xs(lo,level='ticks')if lo!=2000 else one
        dp=one.psnr-prev[('old_'if lo==2000 else '')+'psnr'];di=one.iou-prev[('old_'if lo==2000 else '')+'iou']
        ind=rng.integers(0,len(one),size=(10000,len(one)))
        p=np.quantile(dp.to_numpy()[ind].mean(1),[.025,.975]);v=np.quantile(di.to_numpy()[ind].mean(1),[.025,.975])
        o.append(dict(method=method,mode=mode,before=lo,after=hi,up=int((dp>0).sum()),iou_up=int((di>0).sum()),both=int(((dp>0)&(di>0)).sum()),
           delta_psnr=dp.mean(),psnr_low=p[0],psnr_high=p[1],delta_iou=di.mean(),iou_low=v[0],iou_high=v[1],
           correlation=dp.rank().corr(di.rank()),opposite=' '.join(dp[(dp>0)&(di<0)].index)))
out=pd.DataFrame(o);save(out,'impact')
print(out.query("mode=='repick' and after==8000").round(4).to_string(index=False))
print(s.query("checkpoint=='long' and mode=='repick'").round(5).to_string(index=False))
