"""No model training, predictions, masks, 2D labels or test RGB. Recompute every raw lookup and verify the on-disk W14/V29 branches."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
from old8 import *
import sys,os
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(Path(_sp_project)))
from libs.colmap import colmap
import cv2
cv2.setNumThreads(1)
D=Path((_sp_data + '/gsn-v26/sam2'))
def unpack(m,d,keys):
 data=check_raster(m,d)
 assert len(data)==m['raw']
 out={}
 for k in keys:
  off,dtype,n,swapped=m['map'][k]
  dt=np.dtype(dtype);a=np.frombuffer(data,dtype='u1',offset=off,count=n*dt.itemsize)
  out[k]=(a.reshape(dt.itemsize,n).T.copy()if swapped else a).view(dt).reshape(n)
  if 'arrays'in m:assert sha(out[k])==m['arrays'][k]
 return out
def ck_scene(s,oldcam,oldplan,net,w14):
 ext=s.startswith('d_');short=s[2:]if ext else s
 raw=A/'extended/raw' if ext else O/'gsn-v26/raw';model=(A/'extended' if ext else A)/'models'/f'{s}_sam2_Adaptive.json'
 tag=s+'_sam2'
 if ext:
  folder=D/short;k=read(folder/'camera.json');cams=k['cameras'];train=k['train'];held=k['held']
  assert set(held).isdisjoint(train)
  basis=folder/'basis.npz'
  photo=Path(k['base']);sparse=photo.parent/'sparse'
  if not (sparse/'cameras.bin').exists():sparse=photo.parent
  cc=colmap.read_cameras_binary(sparse/'cameras.bin')
  im={c.name:c.camera_id for c in colmap.read_images_binary(sparse/'images.bin').values()}
 else:
  folder=O/f'gsn-v14/ply/{s}';cams={str(c['view']):c for c in oldcam[s]};train=oldplan[s]['train'];held=oldplan[s]['test']
  assert set(held).isdisjoint(train)
  basis=O/f'gsn-v9/models/general9/local/{s}_sam2.npz'
 b=np.load(basis)
 if ext:assert b['views'].tolist()==train
 eig=b['eig'if ext else 'spectrum'];W=b['W'];mu=b['mu'if ext else'mean']
 expect=np.diag((eig[:32]+np.maximum(eig[32:],0).mean()).clip(1e-9)**(-.5));obs=W.astype('f8')@W.astype('f8').T
 assert W.shape==(32,288)and mu.shape==(288,)and np.max(np.abs(obs-expect))<2.e-4
 m,a=disp(folder/'sam2.ply');n=len(a)
 if ext:
  l=np.load(folder/'lineage.npz')
  valid=np.bincount(l['parent'],minlength=len(l['source']))>0
  assert np.array_equal(l['source'][l['parent']],a[:,61:93])
  w=w14[s].copy();pack=read(U/'w14/ray/manifest.json')[s]
  assert w['sha']==pack['sha'] and w['map']==pack['map'] and w['featureSha']==pack['featureSha'];w['arrays']=pack['arrays']
  assert pack['plySha']==m['ply_sha'] and w['featureSha']==m['feature_sha']
  values=unpack(w,'w14d',['xyz','W','codes','books','fc','temporal','end14'])
  ww=read(U/f'w14/learn/final/{tag}.json');assert ww['W']==sha(values['W'])and ww['idx']==sha(values['codes'])and ww['feature']==m['feature_sha']
  assert sha(a[:,:3])==sha(values['xyz'])
  code=values['fc'].reshape(16,n);book=values['books'].view('f2').reshape(16,256,32)
  rec=np.zeros((n,32),'f4')
  for i in range(16):rec+=book[i][code[i]]
  rec/=np.maximum(1e-8,np.linalg.norm(rec,axis=1,keepdims=True))
  signal=np.any(a[:,61:93],axis=1)
  cos=float(np.einsum('ij,ij->i',a[:,61:93],rec)[signal].mean())
  assert np.array_equal(signal,np.any(rec,axis=1))
  rw14=ww['W'];n0=len(l['source']);used=int(valid.sum())
  del rec,values,l
 else:
  rw14=net[s+'-sam2-syn']['sourceW'];n0=None;used=None;cos=None
 x=read(model);assert x['sha']==hd(model.with_suffix('.npz'))and x['n']==n and x['xyz']==sha(a[:,:3])and x['scene']==s and x['teacher']=='sam2'
 with np.load(raw/f'graph/{tag}.npz')as z:assert x['graph']==sha(z['g'])
 opt=read(raw/f'optics/metrics/{tag}.json');M=np.load(raw/f'optics/map/{tag}.npz')
 assert opt['views']==train==M['views'].tolist()
 assert sha(np.c_[a[:,:3],a[:,54:61]])==opt['geometry10']
 mat=np.array([cams[str(v)]['R']+cams[str(v)]['T']+cams[str(v)]['K']for v in train],'f8')
 assert sha(mat)==opt['camera']
 xy=M['xy'];peak=M['peak'];assert sha(xy)==opt['xy']and sha(peak)==opt['peak']
 offsets=np.full((n,15),-1,'i4');total=0;wrong=0;badpad=0
 err=[];sources=[];ckpts=[]
 for i,v in enumerate(train):
  c=cams[str(v)];w,h=c['size'];assert [w,h]==[M['width'][i],M['height'][i]]
  assert c['K'][2:]==[w/2,h/2]
  fn=raw/f'tokens/sam2/{s}_{v}.npy';r=read(fn.with_suffix('.json'))
  assert r['shape']==[64,64,256]and r['valid_hw']==[64,64]and r['source_hw']==[h,w]and r['resized_hw']==[1024,1024]and r['padding_ltrb']==[0]*4 and r['feature_postprocess']=='none'
  assert r['train']and r['teacher']=='sam2' and r['view']==v and r['scene']==s
  assert hd(fn)==r['file_sha256'] and sha(np.load(fn,mmap_mode='r'))==r['data_sha256']==x['tokens'][str(v)]
  assert hd(Path(r['source']))==r['source_sha256']
  ckpts.append(r['weight_sha256']);sources.append(r['source_sha256'])
  if ext:
   assert c['file_sha']==r['source_sha256'] and c['rgb_sha']==r['rgb_sha256']
   m0=cc[im[c['name']]];assert m0.model=='PINHOLE'
   fx,fy,cx,cy=m0.params;X=round(max(0,2*cx-m0.width));Y=round(max(0,2*cy-m0.height))
   tw=round(2*min(cx,m0.width-cx));th=round(2*min(cy,m0.height-cy))
   rgb=np.array(Image.open(r['source']).convert('RGB'));assert rgb.shape[:2]==(m0.height,m0.width)
   out=cv2.resize(rgb[Y:Y+th,X:X+tw],(w,h),interpolation=cv2.INTER_AREA)
   assert sha(out)==c['rgb_sha']
   err.append(np.linalg.norm([(cx-X)*w/tw-w/2,(cy-Y)*h/th-h/2]))
   assert np.allclose([fx*w/tw,fy*h/th],c['K'][:2])
  else:
   assert c['sha256']==r['source_sha256']and sha(np.array(Image.open(r['source']).convert('RGB')))==r['source_rgb_sha256']
  pick=peak[i]>0;u,vv=xy[i,pick].astype('f8').T
  ix=np.floor((u+.5)*64/w).astype('i4');iy=np.floor((vv+.5)*64/h).astype('i4')
  offsets[pick,i]=i*4096+ix+64*iy
  total+=len(u);wrong+=int(np.sum((ix!=np.floor(u*64/w))|(iy!=np.floor(vv*64/h))))
  if w>h:badpad+=int(np.sum(iy!=np.floor((vv+.5)*64/w)))
  elif h>w:badpad+=int(np.sum(ix!=np.floor((u+.5)*64/h)))
 assert x['lookup']==sha(offsets) and list(x['tokens'])==[str(v) for v in train]
 assert len(set(ckpts))==1
 hits=set(sources)&{cams[str(v)]['file_sha'if ext else'sha256']for v in held if str(v)in cams}
 assert not hits
 return dict(scene=s,n=n,training=len(train),held=len(held),train_source_unique=len(set(sources)),train_held_overlap=len(hits),max_center_residual_px=max(err)if err else None,visible_pairs=total,visible_nodes=int(np.sum(peak.max(0)>0)),wrong_half_offset_fraction=wrong/total,wrong_pad_fraction=badpad/total,sparse_sources=n0,sparse_sources_live=used,zero32=int(np.sum(~a[:,61:93].any(1))),rvq_mean_cos=cos,W14_feature_sha=m['feature_sha'],W14_syn_sha=rw14,projection_sha=sha(W),native_kernel_energy=float(np.square(W[:,:32]).sum()/np.square(W).sum()),encoder_sha=ckpts[0],V29_model_sha=x['sha'],V29_params_sha=sha(json.dumps(x['weights'],sort_keys=True).encode()),V29_lookup_sha=x['lookup'],V29_graph_sha=x['graph'])
if __name__=='__main__':
 oldcam=read(O/'gsn-v23/objects/cameras.json');oldplan=read(O/'gsn-features/plan.json')
 net=js('boot12.js')['packs'];w14=js('fields29.js')
 rows=[]
 for s in sorted(oldcam)+sorted(w14):
  q=ck_scene(s,oldcam,oldplan,net,w14)
  print(s,q['max_center_residual_px'],q['sparse_sources_live'],q['wrong_half_offset_fraction'],flush=True)
  rows.append(q);csvout('paths28.csv',rows)
 assert len(rows)==28 and len(set(q['encoder_sha']for q in rows))==1
 for k in ('W14_syn_sha','W14_feature_sha','projection_sha','V29_model_sha','V29_params_sha','V29_lookup_sha','V29_graph_sha'):assert len(set(q[k]for q in rows))==28
 print('Verified all 28',flush=True)
