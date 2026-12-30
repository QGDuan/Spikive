"""V34 direct correspondence protocol. Recast existing baselines and V35 physical outputs. No decoder sees held RGB or masks."""
from inputs import *
import torch,gc
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(1750*1024**2/torch.cuda.get_device_properties(0).total_memory)
sys.path.insert(0,str(V/'code'))
import paired_eval as prev
cv2=prev.cv2;cv2.setNumThreads(1)
def bit(y,w,h):return np.unpackbits(y,count=w*h).reshape(h,w).astype(bool)
def metric(t,a):
 tp=int((t&a).sum());fp=int(a.sum())-tp;fn=int(t.sum())-tp
 return dict(iou=tp/max(1,tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),tp=tp,fp=fp,fn=fn)
def render_many(s,stage,cloud,masks,views,cam):
 m=prev.op.Scene(cloud/'sam2.ply')
 results={};stats={}
 for v,qs in views.items():
  d=cam[v];original=stage=='core';c=d['old'if original else'new'];w,h=c['size']
  keep,warp=prev.grid(d)
  match=lambda y:y if original else warp(y)
  pic,alpha=prev.fast(m,prev.op.setting(c,3))
  pic=match(pic)
  gt=prev.op.image(prev.photo(d));err=(pic.clamp(0,1)-gt).square()[:,keep].mean()
  psnr=float(-10*torch.log10(err))
  rgb=prev.op.pic(pic)
  file=T/f'photons/{s}/{v}-{stage}.png';file.parent.mkdir(parents=True,exist_ok=True)
  assert cv2.imwrite(str(file),rgb[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
  stats[v]=dict(rgb=sha(rgb),psnr=psnr)
  del rgb,pic,gt,alpha
  render=prev.raster.GaussianRasterizer(raster_settings=prev.rs(c))
  for start in range(0,len(qs),3):
   sub=qs[start:start+3];col=np.zeros((m.n,3),dtype='f4')
   for j,q in enumerate(sub):col[:,j]=np.unpackbits(masks[q],count=m.n)
   y,_,aux=render(means3D=m.xyz,means2D=m.dummy,colors_precomp=prev.tensor(col),opacities=m.op.sigmoid(),scales=m.radius.exp(),rotations=prev.F.normalize(m.quat,dim=1))
   y=prev.from_tensor(match(y)>=.5)
   for j,q in enumerate(sub):results[(q,v)]=np.packbits(y[j]&keep)
   del y,aux
 del m
 return results,stats
@torch.inference_mode()
def run(s,which):
 torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 src=selected(s);k=src['core'];tag=src['tag'];n=src['n'];arm=src['arm']
 prevd=read(HERE/f'replay/{s}.json');new=read(HERE/f'{which}/{s}.json')
 assert hd(T/f'replay/{s}/members.npz')==prevd['preds']
 assert hd(T/f'{which}/{s}/masks.npz')==new['pred']
 assert hd(K/f'ready/{tag}.json')==new['ready'] and new['geometry']==src['geometry']
 cam=get(s);paired=[r for r in fixed()if r['scene']==k]
 photos={int(r['view']):r for r in rows(V/'metrics/matched_photos.csv')if r['scene']==k}
 views={}
 for r in paired:views.setdefault(int(r['view']),[]).append(int(r['q']))
 assert set(views)==set(photos)
 original=V/f'current/{k}';active=V/f'current/{tag}';fresh=K/'ply'/tag
 assert hd(original/'sam2.ply')==src['old_ply'] and hd(active/'sam2.ply')==src['active_ply']and hd(fresh/'sam2.ply')==new['ply']
 m={};score={}
 with np.load(T/f'replay/{s}/members.npz')as a,np.load(T/f'{which}/{s}/masks.npz')as b:
  for label,folder in [('core',original),('active',active),('v35',fresh)]:
   masks={i['q']:b['W14_'+str(i['q'])]if label=='v35'else a[label+'_'+str(i['q'])]for i in src['queries']}
   m[label],score[label]=render_many(s,label,folder,masks,views,cam)
   gc.collect();torch.cuda.empty_cache()
 images=[];out=[];pred={}
 ev={r['q']:r for r in new['events']}
 suffix=arm[-2:]
 with np.load(J/f'legacy/projection/{k}_original.npz')as root,np.load(J/'references/selected.npz')as truth,np.load(X/f'{arm}/{s}/pixel.npz')as prior:
  for v,qs in views.items():
   d=cam[v];w,h=d['old']['size'];common,_=prev.grid(d);srcrow=photos[v]
   st={a:r[v]for a,r in score.items()};assert st['active']['rgb']==st['v35']['rgb']
   for name,target in [('core','core'),('active',arm)]:
    assert abs(st[name]['psnr']-float(srcrow[target+'_psnr']))<1e-4,(s,v,st[name]['psnr'],srcrow[target+'_psnr'])
   images.append(dict(scene=k,extension=s,view=v,common=float(common.mean()),target_core=d['core_role'],target_new=d['new_role'],**{name+'_'+key:val for name,row in st.items()for key,val in row.items()}))
   for q in qs:
    r=next(row for row in paired if int(row['q'])==q and int(row['view'])==v)
    assert d['mode']!='sim3' and int(r['target_inside_34'])==1
    t=r['ref_sha'];ref=truth[t];o=root[f'W14_original_{q}_{v}'];a=prior[f'W14_{q}_{v}']
    assert sha(ref)==t and sha(o)==r['old_sha'] and sha(a)==r['new_sha_'+suffix]
    truth2=bit(ref,w,h)&common;actual=bit(a,w,h)&common
    assert int(truth2.sum())==int(r['ref_visible_34'])
    z={name:bit(mask[q,v],w,h)for name,mask in m.items()}
    assert np.array_equal(z['core'],bit(o,w,h)&common),('original changed',s,q,v,int((z['core']^(bit(o,w,h)&common)).sum()))
    assert np.array_equal(z['active'],actual),('active changed',s,q,v,int((z['active']^actual).sum()))
    entry=dict(scene=k,extension=s,active=arm,method='W14',q=q,name=r['name'],size=r['size'],src=int(r['src']),view=v,x=int(r['x_34']),y=int(r['y_34']),newx=float(r['newx_34']),newy=float(r['newy_34']),tx=int(r['tx_34']),ty=int(r['ty_34']),source=0,registered=True,src_core=r['src_core_34'],src_new=r['src_new_34'],target_core=r['target_core'],target_new=r['target_new'],common=float(common.mean()),seed_34=int(r['seed_'+suffix]),seed_35=ev[q]['seed'],miss_35=int(ev[q]['hit']<0),members_35=ev[q]['selected'],ms_35=ev[q]['ms'],ref_sha=t,ref_area=int(truth2.sum()))
    for label,mask in z.items():
     metric0=metric(truth2,mask)
     entry.update({label+'_'+key:val for key,val in metric0.items()})
     if label!='v35':
      for key in ['precision','recall','iou']:
       target='core_iou' if key=='iou'and label=='core'else ('core_'if label=='core'else'new_')+key+'_'+suffix
       assert abs(float(r[target])-metric0[key])<1.e-10
     arr=m[label][q,v]
     pred[f'{label}_{q}_{v}']=arr;entry[label+'_sha']=sha(arr)
    entry.update(gain=entry['v35_iou']-entry['active_iou'],gap=entry['core_iou']-entry['v35_iou'],same_34=prev.jac(z['core'],z['active']),same_35=prev.jac(z['core'],z['v35']))
    out.append(entry)
 out.sort(key=lambda r:(r['q'],r['view']))
 root=HERE/'projection'/s;px=T/f'projection/{s}/pixel.npz'
 writecsv(root/'seg.csv',out);writecsv(root/'photos.csv',images);savez(px,**pred)
 mb=torch.cuda.max_memory_reserved()/2**20
 save(root/'proof.json',dict(scene=s,rows=len(out),views=len(images),query_source=which,core=src['old_ply'],active=src['active_ply'],fresh=new['ply'],geometry=new['geometry'],prediction=new['pred'],source_sha=hd(HERE/f'inputs/{s}.json'),seg=hd(root/'seg.csv'),photo=hd(root/'photos.csv'),pixel=hd(px),gpu_peak_reserved_mib=mb))
 means=[np.mean([np.mean([r[b+'_iou']for r in out if r['q']==q])for q in ev])for b in ['core','active','v35']]
 print('PASS',s,len(ev),len(out),'IoU',*[round(100*u,2)for u in means],'MiB',mb,flush=True)
if __name__=='__main__':
 for s in [x for x in names if x in sys.argv]or list(names):
  mode='direct'if (HERE/f'direct/{s}.json').is_file()else'independent'
  if (HERE/f'{mode}/{s}.json').is_file():
   proof=HERE/f'projection/{s}/proof.json'
   if proof.exists()and read(proof)['prediction']==read(HERE/f'{mode}/{s}.json')['pred']and '--again'not in sys.argv:continue
   run(s,mode)
