"""Match V34 camera→click→scene weighting. No point selection or parameter choice from the scores."""
from inputs import *
import pandas as pd
def save_df(name,d):
 MET.mkdir(exist_ok=True,parents=True)
 p=MET/(name+'.csv');t=p.with_suffix('.partial');d.to_csv(t,encoding='utf-8-sig',index=False);t.replace(p)
keys=[a+'_'+b for b in ('iou','precision','recall')for a in ('core','active','v35')]+['common','same_34','same_35','gain','gap']
def panel(x):
 return x.groupby(['scene','q'],sort=True)[keys].mean().groupby('scene').mean()
def ci(x):
 vals=np.array(x,float)
 return np.quantile(np.random.default_rng(34051).choice(vals,(10000,len(vals))).mean(1),[.025,.975]).tolist()
def subset(df,label,sub):
 r=dict(method='W14',subset=label,maps=sub.scene.nunique(),points=len(sub[['scene','q']].drop_duplicates()),views=len(sub))
 if len(sub):
  p=panel(sub);r.update(p.mean().to_dict())
  r['gain_low'],r['gain_high']=ci(p.gain);r['gap_low'],r['gap_high']=ci(p.gap)
  vals=sub.groupby(['scene','q']).gain.mean()
  r.update(improved_points=int((vals>1.e-12).sum()),declined_points=int((vals< -1.e-12).sum()),tied_points=int((vals.abs()<=1.e-12).sum()),improved_scenes=int((p.gain>0).sum()),old_gap=r['core_iou']-r['active_iou'])
  r['gap_recovered_fraction']=r['gain']/r['old_gap'] if abs(r['old_gap'])>1e-10 else np.nan
 return r
def diagnose(s,mode):
 tag='d_'+s;j=read(K/f'ready/{tag}.json')
 a=np.memmap(K/f'ply/{tag}/sam2.ply',mode='r',dtype='<f4',shape=(j['n'],110),offset=j['header'])
 c=np.fromfile(K/f'eval/learn/srisk8/{tag}_sam2.idx','<u2')
 f=a[:,61:93];zero=~np.any(f!=0,axis=1)
 assert np.array_equal(zero,c==0)and zero.sum()==j['unassigned']
 adj=np.fromfile(K/f'eval/{tag}.adj','<u4').reshape(len(c),12)
 e=read(HERE/mode/(s+'.json'))['events'];seeds=[]
 for event in e:
  i=event['hit'];z=int(zero[i])if i>=0 else -1
  degree=int(np.count_nonzero(~zero[adj[i]]))if i>=0 else -1
  issue='miss' if i<0 else 'zero_feature' if z else 'singleton' if event['selected']==1 else 'propagated'
  seeds.append(dict(scene=names[s],q=event['q'],physical=i,code=int(c[i])if i>=0 else -1,zero_32=z,observed_neighbors=degree,state=issue,selected=event['selected']))
 return dict(scene=names[s],extension=s,n=len(c),empty=int(zero.sum()),empty_fraction=float(zero.mean()),zero_code_equal=True,clicks=len(e),zero_hits=sum(z['state']=='zero_feature'for z in seeds),miss=sum(z['state']=='miss'for z in seeds),singleton=sum(z['selected']==1 for z in seeds)),seeds
def run():
 records=[];images=[];idents=[];seed_diag=[];all_proofs=[]
 legacy=read(O/'gsn-features/plan.json')
 for s,k in names.items():
  z=selected(s);p=HERE/'projection'/s;a=read(p/'proof.json')
  assert a['pixel']==hd(T/f'projection/{s}/pixel.npz')and a['seg']==hd(p/'seg.csv')and a['photo']==hd(p/'photos.csv')and a['source_sha']==hd(HERE/f'inputs/{s}.json')
  assert a['prediction']==hd(T/a['query_source']/s/'masks.npz')
  all_proofs.append(a)
  diag,events=diagnose(s,a['query_source']);idents.append(diag);seed_diag+=events
  d=get(s);ready=read(K/f'ready/d_{s}.json')
  for row in rows(p/'seg.csv'):
   q=int(row['q']);v=int(row['view']);source=int(row['src'])
   assert d[v]['mode']!='sim3'and d[source]['mode']!='sim3'
   row['new_train_id']=int(d[v]['new_id']);row['target_core_in_w14']=int(v in legacy[k]['train'])
   row['target_extension_in_w14']=int(int(d[v]['new_id'])in ready['train'])
   row['source_extension_in_w14']=int(int(d[source]['new_id'])in ready['train'])
   row['source_core_in_w14']=int(source in legacy[k]['train'])
   assert row['target_extension_in_w14']==int(d[v]['native'])
   row['normalized_seed_status']=next(r['state']for r in events if r['q']==q)
   row['image']=f'{s}_{q:02}_{v:03}.jpg';records.append(row)
  images+=rows(p/'photos.csv')
 writecsv(MET/'matched_transfers.csv',records);writecsv(MET/'matched_photos.csv',images)
 writecsv(MET/'feature_support.csv',idents);writecsv(MET/'seed_evidence.csv',seed_diag)
 d=pd.read_csv(MET/'matched_transfers.csv')
 assert len(d)==134 and len(images)==72 and d[['scene','q']].drop_duplicates().shape[0]==59
 assert not d[['scene','q','view']].duplicated().any()
 assert np.allclose(d.gain,d.v35_iou-d.active_iou) and np.allclose(d.gap,d.core_iou-d.v35_iou)
 p=d.groupby(['scene','extension','method','q','size','src','name','x','y','seed_34','seed_35','miss_35','members_35','normalized_seed_status'],as_index=False)[keys].mean()
 assert len(p)==59;save_df('matched_points',p)
 stage=panel(d);stage['old_gap']=stage.core_iou-stage.active_iou
 stage['points']=p.groupby('scene').size();stage['views']=d.groupby('scene').size()
 stage['base_arm']=d.groupby('scene').active.first()
 stage['new_id']='V35Coverage';stage['method']='W14';save_df('matched',stage.reset_index())
 dfs=[('registered',d),('target_core_held',d[d.target_core=='held']),('target_new_held',d[d.target_new=='held']),('both_target_held',d[(d.target_core=='held')&(d.target_new=='held')]),*d.groupby('size')]
 summary=pd.DataFrame([subset(d,label,sub)for label,sub in dfs])
 basis=pd.read_csv(V/'metrics/matched_summary.csv').query('method=="W14"').set_index('subset')
 for row in summary.itertuples():
  r=basis.loc[row.subset]
  assert (r.maps,r.points,r.views)==(row.maps,row.points,row.views)
  if r.views:
   assert abs(r.core_iou-row.core_iou)<1e-12 and abs(r.active_iou-row.active_iou)<1e-12
   assert abs(r.core_precision_34-row.core_precision)<1.e-12 and abs(r.core_recall_34-row.core_recall)<1.e-12
 save_df('matched_summary',summary)
 additional=[('both_targets_outside_W14_stim',d[(d.target_core_in_w14==0)&(d.target_extension_in_w14==0)]),('all_outside_W14_stim',d[(d.target_core_in_w14==0)&(d.target_extension_in_w14==0)&(d.source_core_in_w14==0)&(d.source_extension_in_w14==0)]),*d.groupby('normalized_seed_status')]
 save_df('diagnostics',pd.DataFrame([subset(d,label,sub)for label,sub in additional]))
 sizes=pd.DataFrame([dict(scene=s,**subset(d,scale,sub))for (s,scale),sub in d.groupby(['scene','size'])]);save_df('by_size',sizes)
 save(MET/'ledger.json',dict(cohort_sha=hd(HERE/'cohort.json'),summary_sha=hd(MET/'matched_summary.csv'),points=len(p),views=len(d),target_photos=len(images),core_reproduced=len(p),active_reproduced=len(p),core_projection_identical=len(d),active_projection_identical=len(d),same_RGB=all(r['active_rgb']==r['v35_rgb']for r in images),max_mib=max(z['gpu_peak_reserved_mib']for z in all_proofs),source=[{'scene':z['scene'],'runtime':z['query_source'],'proof_sha':hd(HERE/f"projection/{z['scene']}/proof.json")}for z in all_proofs]))
 print(summary[['subset','maps','points','views','core_iou','active_iou','v35_iou','gain','gain_low','gain_high','improved_points','declined_points']].round(5).to_string(index=False))
if __name__=='__main__':run()
