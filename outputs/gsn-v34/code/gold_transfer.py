"""After prediction sealing, compare the registered subset of the original 600-point publication panel."""
from paired_eval import *
import zlib,pandas as pd
Y=H/'gold/paired';O=H.parent;GT=O/'gsn-joint/eval/masks'
@torch.inference_mode()
def run(s):
 out=Y/s/'panel.csv'
 if out.exists():return
 d=Y/s;k=names[s];masks=read(d/'sealed.json');pts=read(Y/'rays'/(s+'.json'))
 cams=get(s)
 g=read(H/'gold'/(k+'.json'));assert len(g['items'])==len(pts)
 orig=np.fromfile(H/'gold'/(k+'.ids'),'<u4')
 gold={(int(r['idx']),int(r['draw']),int(r['view'])):r for r in rows(H/'gold/views.csv')if r['scene']==k}
 off=0;requests=defaultdict(list);picks=[]
 for q,(r,t) in enumerate(zip(pts,g['items'])):
  assert (t['x'],t['y'],t['view'])==(r['x0'],r['y0'],r['src'])
  keys=(r['idx'],r['draw']);picks.append(orig[off:off+t['n']].astype('int64'));off+=t['n']
  for key,v in gold.items():
   if key[:2]==keys and cams[key[2]]['mode']!='sim3':requests[key[2]].append((q,v))
 assert off==len(orig)
 cache=defaultdict(dict);models={};lookups={}
 for arm,root in [('core',N/'current'/k),('v33',baseline(s)),('v34',directory(s,'surface'))]:
  models[arm]=op.Scene(root/'sam2.ply')
  if arm!='core':
   src=baseline(s) if arm=='v33'else H/'parts'/('d_'+s)
   p=np.fromfile(src/'surface.i32','<i4') if (src/'surface.i32').is_file()else np.arange(models[arm].n,dtype='i4')
   lookups[arm]=torch.tensor(p,device='cuda',dtype=torch.long)
   for name,meta in masks.items():
    if meta['arm']!=arm:continue
    assert read(root/'sam2.json')['ply_sha']==meta['optical']and meta['parent']==sha(p)
    f=(d/(name+'.z')).read_bytes();assert sha(f)==meta['hash']
    z=np.frombuffer(zlib.decompress(f),dtype='u1').reshape(len(pts),-1)
    cache[arm][name]=np.unpackbits(z,axis=1,count=meta['n'])
 stats=[]
 for v,qs in requests.items():
  cam=cams[v];common,warp=grid(cam)
  parts=[]
  for i,(q,r)in enumerate(qs):
   ref=GT/f"{k}_{r['idx']}_{v}.npz"
   with np.load(ref)as a:fg=a['gt'].astype(bool)&common
   parts.append((fg,dict(scene=k,extension=s,q=q,target=r['target'],idx=r['idx'],draw=r['draw'],src=r['src'],view=v,source=int(r['source']),common=float(common.mean()),ref_area=int(fg.sum()),target_new=cam['new_role'])))
  for arm,m in models.items():
   c=cam['old' if arm=='core'else'new'];w,h=c['size']
   renderer=raster.GaussianRasterizer(raster_settings=rs(c))
   cols=torch.zeros((m.n,3),device='cuda')
   for label in (['core']if arm=='core'else cache[arm]):
    for start in range(0,len(qs),3):
     block=qs[start:start+3];cols.zero_()
     for j,(q,r)in enumerate(block):
      if arm=='core':cols[torch.tensor(picks[q],device='cuda'),j]=1.
      else:
       bits=cache[arm][label][q];cols[:,j]=tensor(bits)[lookups[arm]]
       h0=masks[label]['rows'][q]['h']
       if h0>=0:cols[h0,j]=1.
       parts[start+j][1][label+'_miss']=int(h0<0)
     y,_,aux=renderer(means3D=m.xyz,means2D=m.dummy,colors_precomp=cols,opacities=m.op.sigmoid(),scales=m.radius.exp(),rotations=F.normalize(m.quat,dim=1))
     a=from_tensor((y if arm=='core'else warp(y))>=.5)
     for j,(q,r)in enumerate(block):
      if arm=='core':assert sha(np.packbits(a[j]))==r['mask']
      fg,rec=parts[start+j];result=a[j]&common;assert fg.shape==result.shape and fg.any()
      tp=int((result&fg).sum());fp=int(result.sum())-tp;fn=int(fg.sum())-tp
      rec.update({label+'_'+k0:v0 for k0,v0 in dict(iou=tp/max(1,tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),tp=tp,fp=fp,fn=fn,mask_sha=sha(np.packbits(result))).items()})
  stats.extend(t for fg,t in parts)
 scores(out,stats);print(s,len(pts),len(stats),flush=True)
def merge():
 d=pd.concat([pd.read_csv(p)for p in sorted(Y.glob('*/panel.csv'))],ignore_index=True)
 assert len(d)==990 and d.source.sum()==530
 selected=read(H/'qa/selection.json')['selected']
 d['active_iou']=np.where(('d_'+d.extension).isin(selected),d.v34_base_iou,d.v33_base_iou)
 d.to_csv(Y/'views.csv',index=False,encoding='utf-8-sig')
 fields=[i for i in d if i.endswith('_iou')];records=[]
 for t,b in d.groupby('source'):
  p=b.groupby(['scene','idx','draw'])[fields].mean().groupby(['scene','idx']).mean()
  for sc,q in [('object_mean',p),('scene_mean',p.groupby('scene').mean()),*p.groupby('scene')]:
   line=q.mean().to_dict();records.append(dict(split='source'if t else 'transfer',group=sc,n=len(q),**line))
   if sc in ('scene_mean','object_mean'):print(t,sc,len(q),[round(x,5)for x in line.values()])
 scores(Y/'summary.csv',records)
if __name__=='__main__':
 settings();torch.cuda.set_per_process_memory_fraction(.22)
 todo=[s for s in names if s!='scan24']
 while todo:
  for s in todo.copy():
   if not(Y/s/'sealed.json').exists():continue
   run(s);torch.cuda.empty_cache();todo.remove(s)
  if todo:time.sleep(3)
 merge()
