"""Paired decomposition for unchanged native V14 and retrained V15.

All scalar differences are in percentage points on the same query/view. Error
components have a common IoU denominator for that method and that projection.
No test-derived quantity is imported into learning or propagation.
"""
from pathlib import Path
from collections import Counter
import time, sys, os, json, hashlib, itertools
import pandas as pd
import numpy as np
Z=Path(__file__).resolve().parent;H=Z.parent/'history';OUT=Z/'metrics'
OUT.mkdir(exist_ok=True)
T=['sam1','sam2','dinov3','radio']
S=['scan97','scan24','room','lounge','bonsai','horse','garden','truck']
keys=['scene','teacher','q','view']
coeffs=['iou','f2','biou','precision','recall','miss','spill','edge_leak','edge_miss','retains_click']
methods=['','m','c','n','b','p','r']
def save(name,df):
 out=OUT/name
 compress=dict(method='gzip',compresslevel=5,mtime=0)if name.endswith('.gz') else None
 tmp=out.with_suffix('.part')
 df.to_csv(tmp,index=False,float_format='%.12g',encoding='utf-8-sig',compression=compress)
 tmp.replace(out)
def parts(x):
 A=(x.direction=='A');source=x.source&A
 main=source&(x['size']!='dtu')
 yield 'main43',main
 yield 'all60',source
 yield 'large17',main&(x['size']=='large')
 yield 'small26',main&(x['size']=='small')
 yield 'DTU17',source&(x['size']=='dtu')
 yield 'cross34',~x.source&A&(x['size']!='dtu')
 for sc in S:yield ('source_'+sc if sc.startswith('scan') else sc),source&(x.scene==sc)
def read(models):
 data=[];states=[];rounding=[]
 for v in models:
  for sc,t in itertools.product(S,T):
   prefix=f'{sc}_{t}_{v}'
   path=Z/'checks'/f'{prefix}_paths.csv.gz'
   states.append(pd.read_csv(path))
   evidence=json.loads((Z/'checks'/(prefix+'pn.json')).read_text())
   for obj in evidence.get('rounding',[]):
    assert np.float32(obj['p2'])==.5 and obj['p2']<.5
    rounding.append(dict(scene=sc,teacher=t,version=v,**obj))
   endings=['','pn']+(['gt']if v=='U15'else [])
   for suffix in endings:
    p=H/'views'/(prefix+suffix+'.csv.gz')
    d=pd.read_csv(p)
    assert (d.scene==sc).all()and(d.teacher==t).all()
    data.append(d[d.method.str.startswith(v)|(d.method=='F15')])
 d=pd.concat(data,ignore_index=True)
 assert not d.duplicated(keys+['method']).any()
 assert (d.source==(d.src==d.view)).all()
 d['miss']=d.fn/(d.gt_px+d.fp)
 d['spill']=d.fp/(d.gt_px+d.fp)
 assert np.allclose(d.iou+d.miss+d.spill,1,rtol=0,atol=2e-12)
 assert d['retains_click'].isna().equals(~d.source)
 # Same geometry, same input point, same alpha threshold, same denominator provenance.
 for v in models:
  x=d[d.method.str.startswith(v)|(d.method=='F15' if v=='U15'else False)]
  assert (x.groupby(keys)[['teacher','N','seed','x','y','src','gt_px','coverage']].nunique()==1).all().all()
  assert (x.groupby(keys).method.nunique()==(10 if v=='U15'else 7)).all()
  assert len(x.groupby(keys))==1326*4
  a=x.pivot(index=keys,columns='method',values=['n','fp','fn'])
  # Nonnegative premultiplied alpha makes the projected masks monotone.
  for low,high in [(v+'p',v+'r'),(v+'b',v)]:
   monotone=(a.n[low]<=a.n[high]) & (a.fn[low]>=a.fn[high]) & (a.fp[low]<=a.fp[high])
   if not monotone.all():
    exceptions={(r['scene'],r['teacher'],r['q'])for r in rounding if r['version']==v}
    assert low==v+'p' and all(k[:3] in exceptions for k in a.index[~monotone])
   if low==v+'p':
    for row in rounding:
     if row['version']==v:
      mark=a.loc[(row['scene'],row['teacher'],row['q'])]
      row['projections']=len(mark)
      row['contradicting_count_order']=int((~monotone.loc[(row['scene'],row['teacher'],row['q'])]).sum())
 if rounding:save('rounding15.csv',pd.DataFrame(rounding))
 e=pd.concat(states,ignore_index=True)
 if 'rounded_up' not in e:e['rounded_up']=0
 e.rounded_up=e.rounded_up.fillna(0)
 assert e.rounded_up.sum()==len(rounding)
 assert (e.eligible-e.unreachable+e.rounded_up+e.rescued-e.vetoed+e.terminal==e.selected).all()
 assert len(e)==len(models)*2808 and not e.duplicated(['scene','teacher','q','version']).any()
 e=e.merge(pd.read_csv(H/'query15.csv'),on=['scene','q'],validate='many_to_one',how='left')
 ref=d[d.method.isin(models)&d.source].rename(columns={'method':'version'})
 a=e.merge(ref,on=['scene','q','teacher','version'],validate='one_to_one')
 assert len(a)==len(e)
 for name in ['seed','same','cross','terminal','stop','wait','waves','events']:
  assert np.array_equal(a[name+'_x'],a[name+'_y'])
 assert np.array_equal(a.n,a.selected)
 return d,e
def summarize(d,e,models):
 meta=['teacher','scene','q','view','name','idx','split','direction','source','click','size','src','x','y']
 a=d[meta].drop_duplicates().set_index(keys).sort_index()
 assert len(a)==4*1326
 y=d.pivot(index=keys,columns='method',values=coeffs).sort_index()
 assert a.index.equals(y.index)
 # Raw levels and effects use matching target weights.
 levels=[]
 for split in ('fresh','historical'):
  for group,base in parts(a.reset_index()):
   use=(a.split==split).to_numpy()&base.to_numpy()
   x=y[use]*100
   obj=x.groupby([a.index.get_level_values('scene')[use],a.index.get_level_values('teacher')[use],a.idx[use]]).mean()
   for teacher in ['all',*T]:
    subset=obj if teacher=='all'else obj[obj.index.get_level_values('teacher')==teacher]
    means=subset.mean()
    for method in sorted(y.columns.get_level_values(1).unique()):
     vals=means.xs(method,level=1).to_dict()
     levels.append(dict(split=split,group=group,teacher=teacher,method=method,objects=len(subset)//(4 if teacher=='all'else 1),**vals))
 save('levels15.csv',pd.DataFrame(levels))
 def score(name):return y.xs(name,axis=1,level=1)
 data={}
 for v in models:
  data[v]={
   'reach':score(v+'p')-score(v+'r'),
   'pulse':score(v+'b')-score(v+'p'),
   'terminal':score(v)-score(v+'b'),
   'total':score(v)-score(v+'r'),
   'memory':score(v)-score(v+'m'),
   'local_decay':score(v)-score(v+'c'),
   'distal':score(v)-score(v+'n')}
  r=data[v]
  assert np.nanmax(abs((r['reach']+r['pulse']+r['terminal']-r['total']).to_numpy()))<1e-12
 if 'U15'in models:
  base=score('F15');full=score('U15');w=score('U15g');g=score('U15t')
  data['swap']={
    'W_old_gate':w-base,'W_new_gate':full-g,
    'gate_old_W':g-base,'gate_new_W':full-w,
    'W_average':(w-base+full-g)/2,'gate_average':(g-base+full-w)/2,
    'interaction':full-g-w+base,'combined':full-base}
  r=data['swap']
  assert np.nanmax(abs((r['W_average']+r['gate_average']-r['combined']).to_numpy()))<1e-12
  data['joint']={method:data['U15'][method]-data['U14'][method]for method in data['U14']}
 # Structural summaries use distinct source clicks even if reprojected into several views.
 states=[]
 for split,x in e.groupby('split'):
  for group,mask in parts(x.assign(source=True)):
   if group=='cross34':continue
   z=x[mask]
   for v,h in z.groupby('version'):
    for teacher in ['all',*T]:
     q=h if teacher=='all'else h[h.teacher==teacher]
     sums=q.select_dtypes('number').sum()
     row=dict(split=split,group=group,version=v,teacher=teacher,prompts=len(q),misses=int((q.seed<0).sum()),
              selected=int(sums.selected),eligible=int(sums.eligible),median_waves=float(q.waves.median()))
     for k in ['same','cross','terminal','terminalStop','terminalWait','core_ineligible','core_reconnected','terminal_ineligible',
               'memory_added','memory_removed','recurrent_added','recurrent_removed','timing_added','timing_removed']:
      row[k+'_pct']=100*sums[k]/max(1,sums.selected)
     row['unreachable_pct']=100*sums.unreachable/max(1,sums.eligible)
     row['mean_terminal_pct']=100*(q.terminal/q.selected.clip(lower=1)).mean()
     row['mean_unreachable_pct']=100*(q.unreachable/q.eligible.clip(lower=1)).mean()
     states.append(row)
 save('events15.csv',pd.DataFrame(states))
 # A projection is paired before aggregation. Every target in a group gets equal weight.
 inputs=['scene','teacher','idx','name','size','split','direction','source']
 objs=[];tables=[];loo=[]
 for version,steps in data.items():
  joined=pd.concat(steps,axis=1)*100.
  for split in ('fresh','historical'):
   for group,base in parts(a.reset_index()):
    use=(a.split==split).to_numpy()&base.to_numpy()
    table=joined[use]
    assert len(table)>0
    object_keys=[a.index.get_level_values('scene')[use],a.index.get_level_values('teacher')[use],a.idx[use]]
    objects=table.groupby(object_keys).mean()
    # Absolute changes are taken before aggregation. Opposing effects may cancel
    # over clicks from the same target or across different targets.
    abs_projection=table.abs().groupby(object_keys).mean()
    if group in ('main43','all60','large17','small26'):
     assert len(table)=={'main43':860,'all60':1200 if split=='fresh'else 928,'large17':340,'small26':520}[group]
    for teacher in ['all',*T]:
     sel=np.ones(len(objects),dtype=bool)if teacher=='all'else objects.index.get_level_values('teacher')==teacher
     vis=np.ones(len(table),dtype=bool)if teacher=='all'else table.index.get_level_values('teacher')==teacher
     m=objects[sel].mean();abs_m=abs_projection[sel].mean()
     for step in steps:
      iou=table[vis][step].iou
      tables.append(dict(split=split,group=group,version=version,teacher=teacher,effect=step,views=len(iou),
                     targets=int(sel.sum())//(4 if teacher=='all'else 1),win=int((iou>1e-10).sum()),loss=int((iou< -1e-10).sum()),
                     mean_abs_iou=abs_m[step].iou,mean_abs_f2=abs_m[step].f2,**m[step].to_dict()))
    if group in ('all60','cross34'):
     for step in steps:
      z=objects[step].reset_index()
      z['effect']=step;z['version']=version;z['split']=split;z['group']=group
      objs.append(z)
    if split=='fresh' and group in ('main43','large17','small26','all60'):
     env=np.array(['room+lounge'if sc in ('room','lounge')else sc for sc in objects.index.get_level_values('scene')])
     for held in sorted(set(env)):
      m=objects[env!=held].mean()
      for step in steps:loo.append(dict(group=group,held=held,version=version,effect=step,**m[step].to_dict()))
 eff=pd.DataFrame(tables)
 save('effects15.csv',eff);save('objects15.csv.gz',pd.concat(objs,ignore_index=True));save('loo15.csv',pd.DataFrame(loo))
 print(eff[(eff.split=='fresh')&(eff.group=='main43')&(eff.teacher=='all')][['version','effect','iou','f2','biou','miss','spill']].round(3).to_string(index=False))
 return eff
if __name__=='__main__':
 models=sys.argv[1:]or ['U14','U15']
 assert models in (['U14'],['U14','U15'])
 d,e=read(models)
 summarize(d,e,models)
