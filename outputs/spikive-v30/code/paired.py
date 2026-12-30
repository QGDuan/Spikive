"""Diagnostics only: identical photographs, masks and output rows. Never supplies a decoder input."""
from emit import *
from collections import defaultdict
H=O/'gsn-v34'
sys.path.insert(0,str(H/'code'));import pairs
def cloud(s):
 p=Q/f'current/{s}';meta=js(p/'sam2.json')
 a=np.memmap(p/'sam2.ply','f4','r',meta['header'],(meta['n'],110))
 assert sha(np.ascontiguousarray(a[:,:61]))==meta['geometry_sha']
 return a
def project(a,j,c):
 if j<0:return np.array([np.nan,np.nan])
 u=np.array(c['R']).reshape(3,3)@a[j,:3]+np.array(c['T'])
 return u[:2]/u[2]*c['K'][:2]+c['K'][2:]-.5
def asnew(d,p):return np.asarray(pairs.mapping(d,*p))
def mean(r,k):return float(np.nanmean([float(x[k])for x in r]))
def source():
 hits=[];met=[];views=csvread(Q/'paired/metrics/matched_transfers.csv');bank=np.load(O/'gsn-v33/judge/references/selected.npz')
 for fn in sorted((Q/'paired/inputs').glob('*.json')):
  a=js(fn);s=a['tag'];k=a['core'];cam=pairs.get(fn.stem)
  old,new=cloud(k),cloud(s)
  cfg=js(Q/f'current/{s}/input.json')
  ids=js(Q/'metrics/plan.json')[s]['train'];more=js(V/'metrics/masked/plan.json')[s]['train']
  oldviews=[r['view']for r in js(O/f'gsn-v9/models/general9/local/{k}_sam2.json')['frames']]
  match={int(cam[j]['new_id'])for j in oldviews if str(cam[j]['new_id']).isdigit() and cam[j]['mode']!='sim3'}
  xy=js(V/f'metrics/masked/rays/{s}.json')
  p=H/'paired/light'/fn.stem;l=csvread(p/'views.csv')
  st=js(p/'done.json');assert st['models'][a['arm']]==a['active_ply'] and st['models']['core']==a['old_ply']
  assert sha((p/'views.csv').read_bytes())==st['sha']
  use={int(r['view'])for r in views if r['scene']==k}
  l=[r for r in l if int(r['view'])in use]
  assert len(l)==len(use)
  with np.load(D.parent/f'spikive-v30/masked/eval/rays/{s}.npz')as z:peak=z['peak']
  for q in a['queries']:
   oldid=q['original_id'];j=q['hit']
   data=[r for r in views if r['scene']==k and int(r['q'])==q['q']]
   for r in data:
    t=int(r['view']);d=cam[t];w,h=d['old']['size']
    ref=bank[r['ref_sha']];assert sha(ref)==r['ref_sha']
    y,x=np.nonzero(np.unpackbits(ref,count=h*w).reshape(h,w))
    tx,ty=asnew(d,(x,y))
    pos=project(new,j,d['new']);orig=project(old,oldid,d['old'])
    delta=(np.sqrt((tx-pos[0])**2+(ty-pos[1])**2).min() if j>=0 else np.nan)
    dp=np.sqrt((x-orig[0])**2+(y-orig[1])**2).min()
    drift=np.linalg.norm(asnew(d,orig)-pos)
    hits.append(dict(scene=k,tag=s,q=q['q'],name=r['name'],size=r['size'],target=t,mass=q['mass'],old=oldid,hit=j,core_cka=mean(l,'core_cka'),extension_cka=mean(l,a['arm']+'_cka'),direct_support=int((peak[:15,j]>0).sum()) if j>=0 else 0,expanded_support=int((peak[:,j]>0).sum()) if j>=0 else 0,core_iou=r['core_iou'],direct_iou=r['v35_iou'],core_distance=float(dp),extension_distance=float(delta),drift_px=float(drift),core_close=int(dp<=2),extension_close=int(delta<=2)))
  f=[x for x in hits if x['scene']==k]
  met.append(dict(scene=k,tag=s,registered_old=len(match),overlap15=len(match&set(ids)),overlapNew=len(match&set(more)),n0=len(old),n1=len(new),train0=15,train1=len(more),photos=len(l),views=len(f),core_cka=mean(l,'core_cka'),extension_cka=mean(l,a['arm']+'_cka'),core_psnr=mean(l,'core_psnr'),extension_psnr=mean(l,a['arm']+'_psnr'),within2px0=mean(f,'core_close'),within2px1=mean(f,'extension_close'),median_drift_px=float(np.nanmedian([x['drift_px']for x in f])),core_iou=mean(f,'core_iou'),direct_iou=mean(f,'direct_iou')))
  print(k,*(round(met[-1][key],3)for key in ['core_cka','extension_cka','core_psnr','extension_psnr','within2px0','within2px1','median_drift_px']),flush=True)
 assert len(hits)==134
 table(V/'metrics/geometry.csv',met);table(V/'metrics/centers.csv',hits)
if __name__=='__main__':source()

