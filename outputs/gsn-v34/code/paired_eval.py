"""Fixed original rays, matched source pixels. Primary includes only direct source+target camera pairs.
Reproject continuously to the exact original SAM2 reference grid. Never resample its binary mask."""
from base34 import *
import pairs as pair
from pairs import X,names,rows,get
from collections import defaultdict
import csv
from verify_field import feature
J=N/'judge'
def scores(f,records):
 f.parent.mkdir(exist_ok=True,parents=True)
 t=f.with_suffix('.tmp')
 with t.open('w',encoding='utf-8-sig')as out:
  w=csv.DictWriter(out,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 t.replace(f)
def grid(d):
 w,h=d['old']['size']
 y,x=np.indices((h,w),dtype=np.float64)
 i,j=pair.mapping(d,x,y)
 i[np.abs(i)<1e-8]=0;j[np.abs(j)<1e-8]=0
 i[np.abs(i-w+1)<1e-8]=w-1;j[np.abs(j-h+1)<1e-8]=h-1
 common=(i>=0)&(j>=0)&(i<=w-1)&(j<=h-1)
 g=tensor(np.stack([2*(i+.5)/w-1,2*(j+.5)/h-1],2))[None]
 def align(xx):return F.grid_sample(xx[None],g,mode='bilinear',padding_mode='zeros',align_corners=False)[0]if d['warp']else xx
 return common,align
def photo(d):
 f=Path(d['old']['source']);assert sha(f.read_bytes())==d['old']['sha256']
 a=cv2.imread(str(f),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
 return cv2.cvtColor(a,cv2.COLOR_BGR2RGB)
def groups(s):
 k=names[s];ans=defaultdict(list)
 for r in rows(J/f'legacy/projection/{k}.csv'):
  if r['mode']=='original':ans[int(r['view'])].append(r)
 return ans
def geometry(s,arm):
 if arm=='v33':return baseline(s)
 return directory(s,'sensor' if s in dtu else 'surface_dc')
def band(c):
 return 'direct' if c['mode']!='sim3' else 'sim3'
def jac(a,b):
 x=int((a&b).sum());return x/max(1,int((a|b).sum()))
@torch.inference_mode()
def seg(s,arm):
 dst=X/arm/s
 if (dst/'seg.json').exists():return
 p=X/'pred'/arm/s;lock=read(p/'lock.json')
 assert sha((p/'masks.npz').read_bytes())==lock['pred']
 cam=get(s);k=names[s];rays=read(X/'rays'/(s+'.json'))
 events={(e['q'],e['method']):e for e in lock['events']}
 cloud=baseline(s) if arm=='v33' else directory(s,'surface')
 assert read(cloud/'sam2.json')['ply_sha']==lock['geometry']
 m=op.Scene(cloud/'sam2.ply')
 out=[];data={};qmap={}
 with np.load(p/'masks.npz')as pred,np.load(J/f'legacy/projection/{k}_original.npz')as prior,np.load(J/'references/selected.npz')as truth:
  for v,items in groups(s).items():
   d=cam[v];c=d['new'];w,h=c['size']
   common,warp=grid(d)
   assert common.mean()>.80
   render=raster.GaussianRasterizer(raster_settings=rs(c))
   collapse=lambda pack:np.unpackbits(pack,count=w*h).reshape(h,w).astype(bool)
   for block in range(0,len(items),3):
    items0=items[block:block+3];col=np.zeros((m.n,3),dtype='f4')
    for j,r in enumerate(items0):
     col[:,j]=np.unpackbits(pred[r['method']+'_'+r['q']],count=m.n)
    y,_,aux=render(means3D=m.xyz,means2D=m.dummy,colors_precomp=tensor(col),opacities=m.op.sigmoid(),scales=m.radius.exp(),rotations=F.normalize(m.quat,dim=1))
    result=from_tensor(warp(y)>=.5)
    for j,r in enumerate(items0):
     q=int(r['q']);mode=r['method'];t=f'{mode}_{q}_{v}';src=int(r['src']);z=rays[q]
     assert z['q']==q and src==z['src'] and z['x0']==int(r['x']) and z['y0']==int(r['y'])
     a=prior[f'{mode}_original_{q}_{v}'];b=truth[r['ref_sha']]
     assert sha(a)==r['pred_sha']and sha(b)==r['ref_sha']
     orig,ref=collapse(a),collapse(b)
     assert abs(jac(orig,ref)-float(r['iou']))<1e-8
     cur=result[j]&common;data[t]=np.packbits(cur)
     fg=ref&common;o=orig&common
     e=events[q,mode]
     ix=int(r['tx']);iy=int(r['ty'])
     entry=dict(scene=k,extension=s,arm=arm,q=q,name=r['name'],method=mode,size=r['size'],source=int(r['source']),src=src,view=v,x=z['x0'],y=z['y0'],newx=z['x'],newy=z['y'],tx=ix,ty=iy,
       registered=band(cam[src])=='direct'and band(d)=='direct',actual_pair=band(d),src_core=cam[src]['core_role'],src_new=cam[src]['new_role'],
       target_core=d['core_role'],target_new=d['new_role'],new_feature_train=d['native'],common=float(common.mean()),target_inside=int(common[iy,ix]),
       ref_visible=int(fg.sum()),ref_area=int(ref.sum()),miss=int(e['hit']<0),forced=int(e['forced']),seed=e['seed'],ms=e['ms'],same=jac(o,cur),
       xor=int((o^cur).sum()),ref_sha=r['ref_sha'],old_sha=r['pred_sha'],new_sha=sha(data[t]))
     for label,mask in [('core',o),('new',cur)]:
      tp=int((mask&fg).sum());fp=int(mask.sum())-tp;fn=int(fg.sum())-tp
      entry.update({label+'_'+kk:vv for kk,vv in dict(iou=tp/max(1,tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),tp=tp,fp=fp,fn=fn).items()})
     out.append(entry)
 dst.mkdir(exist_ok=True,parents=True)
 np.savez_compressed(dst/'pixel.npz',**data);scores(dst/'seg.csv',out)
 write(dst/'seg.json',dict(cloud=lock['geometry'],rays=lock['ref'],seg=sha((dst/'seg.csv').read_bytes()),masks=sha((dst/'pixel.npz').read_bytes())))
 print(s,arm,len(out),'scored',flush=True)
if __name__=='__main__':
 settings();torch.cuda.set_per_process_memory_fraction(.10)
 todo=[(s,v)for v in ('v33','v34')for s in names]
 while todo:
  for s,v in todo.copy():
   if not (X/'pred'/v/s/'lock.json').exists():continue
   seg(s,v);torch.cuda.empty_cache();todo.remove((s,v))
  if todo:time.sleep(4)
