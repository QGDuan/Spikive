"""Post-seal explanation only. Measure how often a foreground contribution shares a representation
with background. No addresses, masks, weights, prompts, or learned parameters leave this evaluator."""
from paired_eval import *
import pandas as pd
import hashlib
from aggregate34 import panel
def labels(s,arm,root):
 core=arm=='core';t=names[s]if core else 'd_'+s
 z=T/'fit'/t
 m=read(root/'sam2.json');n=m['n']
 if core:
  owner=np.arange(n);raw=ply(root)[:,61:93]
 else:
  ref=baseline(s)if arm=='v33'else H/'parts'/t
  owner=np.fromfile(ref/'surface.i32','<i4')if(ref/'surface.i32').is_file()else np.arange(n)
  l=np.load(D/s/'lineage.npz');raw=l['source'][l['parent']]
 codes=np.fromfile(z/'codes','<u2');assert n==len(owner)and len(raw)==len(codes)
 assert sha(raw)==read(H/'w14/archive/time'/(t+'_sam2.json'))['feature_sha']
 def compact(f):return np.unique(np.ascontiguousarray(f).view('V128').reshape(-1),return_inverse=True)[1].reshape(-1)
 return dict(owner=owner,code=codes[owner],feature=compact(raw)[owner],surface=compact(ply(root)[:,61:93]))
def concentration(a,b):
 total=a+b;denom=a.sum()
 return float((a*a/np.maximum(total,1.e-20)).sum()/denom)if denom>0 else 0.
def score(s,arm):
 k=names[s];p=H/'gold/contribution'/f'{arm}_{k}.csv'
 if p.exists():return
 core=arm=='core';root=N/'current'/k if core else (baseline(s)if arm=='v33'else directory(s,'surface'))
 m=op.Scene(root/'sam2.ply');cam=get(s);maps=labels(s,arm,root)
 sel=rows(X/'v34'/s/'seg.csv');obs=defaultdict(list)
 for r in sel:
  if r['registered']=='True'and r['method']=='W14'and r['source']=='0':obs[int(r['view'])].append(r)
 data=[]
 with np.load(J/'references/selected.npz')as ref:
  for v,items in obs.items():
   d=cam[v];common,warp=grid(d);c=d['old'if core else'new'];w,h=c['size']
   rgb=torch.ones_like(m.xyz,requires_grad=True)
   y,_,aux=raster.GaussianRasterizer(raster_settings=rs(c))(means3D=m.xyz,means2D=m.dummy,colors_precomp=rgb,opacities=m.op.detach().sigmoid(),scales=m.radius.detach().exp(),rotations=F.normalize(m.quat.detach(),dim=1))
   if not core:y=warp(y)
   for i0 in range(0,len(items),2):
    parts=items[i0:i0+2]
    masks=[common]+[common&np.unpackbits(ref[r['ref_sha']],count=w*h).reshape(h,w).astype(bool)for r in parts]
    weights=tensor(np.stack(masks+[common]*(3-len(masks))).astype('f4'))
    hit=torch.autograd.grad(y,rgb,grad_outputs=weights,retain_graph=(i0+2<len(items)))[0]
    error=float((hit.double().sum(0)-(y.detach()*weights).sum((1,2))).abs().div(hit.double().sum(0).clamp_min(1.)).max())
    assert error<.002,(s,v,arm,error)
    contrib=from_tensor(hit).astype(np.float64).clip(0)
    for j,r in enumerate(parts):
     a=contrib[:,1+j];b=np.maximum(0,contrib[:,0]-a)
     z=dict(scene=k,extension=s,arm=arm,q=int(r['q']),name=r['name'],view=v,size=r['size'],energy_error=error,
            area=r['ref_visible'],alpha=float(a.sum()/int(r['ref_visible'])),one_row=concentration(a,b),foreground=float(a.sum()/(a+b).sum()))
     for name,idx in maps.items():
      z[name]=concentration(np.bincount(idx,weights=a),np.bincount(idx,weights=b))
     z['null_frac']=float(a[maps['code']==0].sum()/max(a.sum(),1e-12))
     data.append(z)
   del y,aux
 scores(p,data);print(arm,s,len(data),flush=True)
def summarize():
 df=pd.concat([pd.read_csv(p)for p in (H/'gold/contribution').glob('*.csv')])
 assert len(df)==402
 keys=['alpha','one_row','owner','code','feature','surface','foreground','null_frac']
 by=[];avg=[]
 for (arm,mask),d in [( (arm,k),q) for arm,y in df.groupby('arm')for k,q in [('all',y),*y.groupby('size')]]:
  a=panel(d,keys);avg.append(dict(arm=arm,subset=mask,**a.mean().to_dict()))
  if mask=='all':by.extend(a.reset_index().assign(arm=arm).to_dict('records'))
 scores(H/'metrics/contribution.csv',by);scores(H/'metrics/contribution_all.csv',avg)
 df.groupby(['arm','scene','q','name'])[keys].mean().reset_index().to_csv(H/'metrics/contribution_points.csv',encoding='utf-8-sig',index=False)
 print(pd.DataFrame(avg).round(4).to_string(index=False))
if __name__=='__main__':
 settings();torch.cuda.set_per_process_memory_fraction(.18)
 for s in names:
  if s=='scan24':continue
  for arm in ['core','v33','v34']:score(s,arm);torch.cuda.empty_cache()
 summarize()
