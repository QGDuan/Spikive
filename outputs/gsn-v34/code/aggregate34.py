"""Publish one evidence table per question. Keep unpaired scenes, simulated poses and held subsets distinct."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
H=Path(__file__).resolve().parents[1];N=H.parent/'gsn-v33';X=H/'paired';M=H/'metrics';R=H/'w14'
T=Path((_sp_data + '/gsn-v34'))
def read(p):return json.loads(p.read_bytes())
def save(name,x):x.to_csv(M/(name+'.csv'),encoding='utf-8-sig',index=False)
def union(p):return pd.concat([pd.read_csv(f) for f in sorted(p)],ignore_index=True)
def panel(x,keys):
 return x.groupby(['scene','q'],sort=True)[keys].mean().groupby('scene').mean()
def ci(v):
 vals=np.array(v,float)
 return np.quantile(np.random.default_rng(34051).choice(vals,(10000,len(vals))).mean(1),[.025,.975]).tolist()
def group(s):
 s=s.removeprefix('d_')
 return 'DTU' if s.startswith(('scan','dtu_')) else ('TT' if s[0].isupper()else 'Mip')
def frames():
 out=[]
 for sg in (H/'code/targets.txt').read_text().split():
  kind=group(sg);final='sensor'if kind=='DTU'else'surface_dc'
  for arm in [final,'surface']:
   geom=read(T/arm/sg/'sam2.json')
   m=read(H/'qa'/arm/(sg+'_all.json'))
   assert m['scene']==sg and m['cloud']==geom['ply_sha']
   for v in m['rows']:
    row=dict(scene=sg,group=kind,arm=arm,shot='final'if arm==final else'growth',view=v['view'],ref=v['im'],part=v['part'])
    for z in ['old','next']:
     row.update({z+'_'+k:v[z][k]for k in ('psnr','ssim','coverage','mae')})
    out.append(row)
  def ply(folder):
   meta=read(folder/'sam2.json')
   return np.memmap(folder/'sam2.ply',mode='r',offset=meta['header'],shape=(meta['n'],110),dtype='<u4')
  x,y=ply(T/final/sg),ply(T/'surface'/sg)
  assert np.array_equal(x[:,:6],y[:,:6])and np.array_equal(x[:,9:],y[:,9:])
 f=pd.DataFrame(out);save('optics_all',f)
 feat=pd.read_csv(M/'features.csv')
 match=f.query('part=="held" and shot=="final"').merge(feat,on=['scene','group','view'],suffixes=['','_cos'],validate='one_to_one')
 assert len(match)==80 and (match.ref==match.image).all()
 save('optics_features',match)
 data=[]
 for k,r in [('all',match),('TT+Mip',match[match.group!='DTU']),*match.groupby('group')]:
  q=r.groupby('scene').mean(numeric_only=True)
  data.append(dict(batch=k,scenes=len(q),views=len(r),psnr_up=sum(r.next_psnr>r.old_psnr),ssim_up=sum(r.next_ssim>r.old_ssim),cos_up=sum(r.new>r.ref_cos),**q[['old_psnr','next_psnr','old_ssim','next_ssim','ref_cos','new','old_coverage','next_coverage']].mean().to_dict()))
 summary=pd.DataFrame(data);save('final_rgb',summary);print(summary.round(5).to_string(index=False))
def pairs():
 # Count every projection once per method, once per arm. Main paired data exclude all virtual cameras.
 d=union(X.glob('v*/*/seg.csv'))
 assert set(d.arm)=={'v33','v34'}and len(d.extension.unique())==8
 q=d.query('extension!="scan24" and source==0 and registered').copy()
 assert q.target_inside.min()==1 and q.ref_visible.min()>0 and len(q)==134*4*2
 assert q[['scene','q']].drop_duplicates().shape[0]==59
 cols=['scene','method','q','src','view','name','ref_sha','old_sha','core_iou','target_core','target_new','size']
 r=q[q.arm=='v33'].merge(q[q.arm=='v34'],on=cols,validate='one_to_one',suffixes=('_33','_34'))
 assert len(r)==134*4
 r['seed_changed']=r.seed_33!=r.seed_34
 live={v[2:]for v in read(H/'qa/selection.json')['selected']}
 r['active']=np.where(r.extension_34.isin(live),'v34','v33')
 r['active_iou']=np.where(r.active=='v34',r.new_iou_34,r.new_iou_33)
 save('matched_transfers',r)
 lights=union(X.glob('light/*/views.csv'))
 lights=lights[lights.registered&(lights.extension!='scan24')]
 ids=q[['scene','view']].drop_duplicates()
 l=lights.merge(ids,on=['scene','view'],validate='one_to_one')
 assert len(l)==len(ids)
 save('matched_photos',l)
 lout=l.groupby('scene').mean(numeric_only=True)
 keys=['core_iou','new_iou_33','new_iou_34','active_iou','same_33','same_34','core_precision_34','new_precision_33','new_precision_34','core_recall_34','new_recall_33','new_recall_34','common_34','seed_changed','miss_33','miss_34']
 pts=r.groupby(['scene','method','q','size','src','name','x_34','y_34','seed_33','seed_34'],as_index=False)[keys].mean();save('matched_points',pts)
 core=union([p for p in (N/'judge/legacy/projection').glob('*.csv')if p.stem in ['horse','truck','garden','bonsai','room','lounge','scan24','scan97']])
 core=core.query('mode=="original" and source==0')
 details=[];score=[]
 for m,b in r.groupby('method'):
  for scene,a in core[core.method==m].groupby('scene'):
   sel=b[b.scene==scene];row=dict(scene=scene,method=m,full_pts=a.q.nunique(),full_views=len(a),full_iou=a.groupby('q').iou.mean().mean(),paired_pts=sel.q.nunique(),paired_views=len(sel))
   if len(sel):
    row.update(panel(sel,keys).loc[scene].to_dict())
    row.update(lout.loc[scene].to_dict());row.update(photos=int((l.scene==scene).sum()),active=sel.active.iloc[0])
   details.append(row)
  for label,t in [('registered',b),('target_core_held',b[b.target_core.eq('held')]),('target_new_held',b[b.target_new.eq('held')]),('both_target_held',b[b.target_core.eq('held')&b.target_new.eq('held')]),*b.groupby('size')]:
   rec=dict(method=m,subset=label,maps=t.scene.nunique(),points=len(t[['scene','q']].drop_duplicates()),views=len(t))
   if len(t):
    v=panel(t,keys);rec.update(v.mean().to_dict())
    rec['low'],rec['high']=ci(v.new_iou_34-v.core_iou)
    rec['recovered_points']=int((t.groupby(['scene','q']).new_iou_34.mean()>t.groupby(['scene','q']).new_iou_33.mean()).sum())
   score.append(rec)
 details=pd.DataFrame(details);score=pd.DataFrame(score)
 save('matched',details);save('matched_summary',score)
 print(score.query('method in ["W14","Adaptive"] and subset=="registered"')[['method','views','points','core_iou','new_iou_33','new_iou_34','active_iou','same_34','low','high']].round(5).to_string(index=False))
 print('paired photos',len(l),'target train split',l.groupby(['core_role','new_role']).size().to_dict(),lout[['core_psnr','v33_psnr','v34_psnr','core_cka','v33_cka','v34_cka','core_coverage','v33_coverage','v34_coverage']].mean().round(5).to_dict())
 # Approach comparison within a click. Different point sets have no shared neuron ID.
 sim=d.query('not registered and source==0')
 save('estimated_only',sim)
def fit():
 trace=pd.DataFrame([r for f in sorted((R/'check').glob('*.json'))for r in read(f)])
 assert len(trace)==68 and trace.max_dt.max()==0 and trace.max_de.max()==0
 trace['variant']=np.where(trace.scene.str.startswith('d_'),trace.tag,'core')
 trace['repeated']=1-trace.unique/trace.n;trace['kept']=trace.time_used/trace.budget;trace['terminal_kept']=trace.readout_used/trace.budget
 trace['seed_gap']=trace.seed_surface_diff/trace.active
 save('fit34',trace)
 t=trace.groupby('variant').mean(numeric_only=True);save('fit_summary',t.reset_index())
 d=union((R/'scores').glob('*.csv'));ls=list((R/'lift_scores').glob('*.csv'))
 assert d.scene.nunique()==20
 if len(ls)==20:
  y=union(ls)
  q=['panel','scene','q','view','iou']
  u=d.query('arm=="base"')[q].sort_values(q).reset_index(drop=True)
  v=y.query('arm=="base"')[q].sort_values(q).reset_index(drop=True)
  pd.testing.assert_frame_equal(u,v)
  d=pd.concat([d,y[y.arm!='base']],ignore_index=True)
  lift=[]
  for f in sorted((R/'lift').glob('*.json')):
   z=read(f);lift.extend([dict(scene=z['tag'],n=z['n'],seen=z['seen'],training=len(z['train']),**r)for r in z['scores']])
  save('relift',pd.DataFrame(lift))
 src=d[d.source==1][['panel','scene','q','arm','area']].rename(columns={'area':'srcarea'})
 d=d[d.source==0].merge(src,on=['panel','scene','q','arm'],how='left',validate='many_to_one')
 assert d.srcarea.isna().sum()==0
 d['size']=np.where(d.srcarea>=.05,'large',np.where(d.srcarea<.01,'small','medium'))
 save('w14_controls',d)
 records=[];detail=[]
 for k,b in d.groupby('panel'):
  for kind,q in [('all',b),*b.groupby('size')]:
   cols=['iou','precision','recall','same','cross','touched','terminal','ms']
   l=q.groupby(['scene','q','arm'])[cols].mean().groupby(['scene','arm']).mean().reset_index()
   base=l[l.arm=='base'].set_index('scene')
   if kind=='all':detail.append(l.assign(panel=k))
   for arm,block in l.groupby('arm'):
    m=block.set_index('scene');a=m.iou-base.iou
    ff=q[q.arm==arm];count=ff[['scene','q']].drop_duplicates()
    records.append(dict(panel=k,subset=kind,arm=arm,maps=len(m),clicks=len(count),transfers=len(ff),**m[cols].mean().to_dict(),gain=a.mean(),low=ci(a)[0],high=ci(a)[1],p50=ff.drop_duplicates(['scene','q']).ms.median()))
 result=pd.DataFrame(records);save('w14_arms',result);save('w14_scene_arms',pd.concat(detail))
 print(result[result.subset=='all'].pivot(index='panel',columns='arm',values='iou').round(5).to_string())
 print('lift',len(ls))
def identity(version):
 p=H/'identity'/version
 rec=[]
 for f in sorted(p.glob('*.json')):
  if f.stem=='proof':continue
  a=read(f);b=a.get('clicks',[]);core=bool(b)
  assert all(a['agreement'])and len(a['agreement'])==len(b)+32
  assert all(r['archive']and r['code']for r in b)
  if core:assert a['hashesEqual'] and a['synPackage'][0]==a['synPackage'][1]
  else:assert a['raw']==a['live']
  rec.append(dict(scene=a['scene'],n=a['n'],legacy=len(b),probes=32,web_views=sum(r['webPick']is not None for r in b),both_pickers=sum(r['oldPick']is not None and r['webPick']==r['oldPick']==r['seed']for r in b),archive=True,graph=True,feature_container_changed=a['featurePackage'][0]!=a['featurePackage'][1] if core else None))
 assert (p/'proof.json').exists()and len(rec)==28 and sum(r['legacy']for r in rec)==71
 save('identity_'+version,pd.DataFrame(rec))
def secondary():
 record=[]
 for arm in ['surface','family','sense_old_coordinate','sense_old_visibility','sense_surface_coordinate','sense_surface_visibility']:
  df=union((M/arm).glob('*.csv'))
  assert df.scene.nunique()==20
  for (panel_name,mode),grouped in df[df.source==0].groupby(['panel','method']):
   a=grouped.groupby(['scene','q']).repick_iou.mean().groupby('scene').mean()
   record.append(dict(arm=arm,panel=panel_name,method=mode,maps=len(a),iou=a.mean()))
 save('auxiliary',pd.DataFrame(record))
if __name__=='__main__':
 identity('gsn-v33')
 if (H/'identity/gsn-v34/proof.json').exists():identity('gsn-v34')
 frames();pairs();fit();secondary()
