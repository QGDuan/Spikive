"""Audit exact frozen-column lineage from the historical point initializer.
An inherited vertex with several possible donors is reported as ambiguous.
"""
from pathlib import Path
import os,sys,json,csv,hashlib,zipfile,gc
import numpy as np
import torch,zstandard as zstd
from plyfile import PlyData
from grid7 import plan
from input5_geometry import workspace
from libs.colmap.colmap import read_colmap_model
import export8 as E
from table6 import read,write
root=Path(__file__).resolve().parents[1]
dst=root/'metrics'
V9=root.parent/'gsn-v9';V10=root.parent/'gsn-v10'
def semantic(a):
 return np.stack([a[f'semantic_{i}']for i in range(32)],axis=1).astype('<f4')
def lines(a):return np.ascontiguousarray(a).view('V128').ravel()
def raw(sc):
 n=E.receipt(sc,'rgb')['n']
 with zipfile.ZipFile(E.V5/f'checkpoints/relief/{sc}.zip')as z:
  c=z.read('feature.zst')
  assert c==(E.STORE/sc/'fixed.zst').read_bytes()
  out=np.frombuffer(zstd.ZstdDecompressor().decompress(c),'<f4').reshape(n,49)[:,:32].copy()
  assert E.sha(out)==E.receipt(sc,'rgb')['feature_sha256']
  return out
def global8(sc):
 r=E.receipt(sc,'sam1')
 x=E.unshuffle(zstd.ZstdDecompressor().decompress(E.read_part(E.STORE/sc,r,'sam1.zst')),r['n'],44)[:,12:].copy()
 assert E.sha(x)==r['feature_sha256']
 return x
def local(sc):
 r=json.loads((V10/f'ply/{sc}/sam1.json').read_text())
 x=np.memmap(V10/'ply'/r['path'],'<f4',mode='r',offset=r['header'],shape=(r['n'],110))[:,61:93].copy()
 v9=json.loads((V9/f'models/general9/local/{sc}_sam1.json').read_text())
 assert E.sha(x)==r['feature_sha']==v9['feature']
 return x
def donors(sc,init,records):
 d=workspace(sc)
 cams,ims,pts=read_colmap_model(d)
 assert len(pts)==len(init)
 xyz=np.stack([init[k]for k in ('x','y','z')],axis=1)
 assert np.array_equal(xyz,np.array([s.xyz for s in pts.values()]).round(6).astype('f4'))
 f=semantic(init);pids=np.array(list(pts),dtype='i8');per=np.argsort(pids);ordered=pids[per]
 test=set(plan[sc]['test']);train=set(plan[sc]['train'])
 found=np.zeros(len(f),'i4');held=np.zeros_like(found);selected=np.zeros_like(found)
 for im in ims.values():
  path=d/'semantics'/(Path(im.name).stem+'.pt')
  if not path.exists():continue
  v=int(Path(im.name).stem)
  cam=cams[im.camera_id]
  valid=im.point3D_ids>=0
  ids=im.point3D_ids[valid]
  ix=per[np.searchsorted(ordered,ids)]
  assert np.array_equal(pids[ix],ids)
  xy=im.xys[valid]
  z=torch.load(path,map_location='cpu',weights_only=True).numpy()
  h,w=z.shape[1:]
  u,vv=(xy*[w,h]/[cam.width,cam.height]).astype('i4').T
  ok=(u>=0)&(u<w)&(vv>=0)&(vv<h)
  x=z[:,vv[ok],u[ok]].T
  # PLY writes every float with six decimals. Recover its exact representation.
  idx=ix[ok]
  match=np.all(np.round(x.astype('f8'),6).astype('f4')==f[idx],axis=1)
  hit=idx[match]
  np.add.at(found,hit,1)
  if v in test:np.add.at(held,hit,1)
  if v in train:np.add.at(selected,hit,1)
  records.append(dict(scene=sc,view=v,train15=int(v in train),holdout=int(v in test),samples=len(x),matched=len(hit)))
  del z
 return found,held,selected
def run():
 allrows=[];frames=[];banks=[]
 for sc in E.SCENES:
  r=workspace(sc)
  base=r/'points3d_with_features.ply'
  meta=json.loads((E.V5/f'models/training_relief_{sc}.json').read_text())
  assert E.sha(base.read_bytes())==meta['init_sha256']
  a=PlyData.read(base)['vertex'].data
  b=semantic(a);raw5=raw(sc)
  u,inv,count=np.unique(lines(raw5),return_inverse=True,return_counts=True)
  assert np.all(np.isin(u,lines(b)))
  assert np.all(np.linalg.norm(raw5,axis=1)>0)
  row=dict(scene=sc,n=len(raw5),initial=len(b),init_sha=meta['init_sha256'],inherited=int(np.isin(lines(raw5),lines(b)).sum()),distinct=len(u),
      peak_family=count.max(),mean_family=len(raw5)/len(u),matched_initial='',unique_donor='',donor_train15='',donor_test='',children_test_min='',children_test_max='')
  if sc=='scan24':
   prior=E.ROOT.parents[1]/'work/stop/perf_scene/gs_model/gs_30000.ply'
   cfg=json.loads((r/'ready.json').read_text())
   assert E.sha(prior.read_bytes())==cfg['source_sha256']
   assert np.array_equal(b,semantic(PlyData.read(prior)['vertex'].data))
  else:
   found,held,selected=donors(sc,a,frames)
   has=held>0
   possible=lines(b)[has]
   definite=np.setdiff1d(possible,lines(b)[found!=held])
   row.update(matched_initial=int((found>0).sum()),unique_donor=int((found==1).sum()),donor_train15=int((selected>0).sum()),donor_test=int(has.sum()),
      children_test_min=int(count[np.isin(u,definite)].sum()),children_test_max=int(count[np.isin(u,possible)].sum()))
  allrows.append(row);write(dst/'a11_inheritance.csv',allrows)
  if frames:write(dst/'a11_donors.csv',frames)
  print(sc,len(raw5),len(b),len(u),row['matched_initial'],row['donor_test'],row['children_test_min'],flush=True)
  for label,fn in [('V5',lambda _:raw5),('V8',global8),('V10',local)]:
   f=fn(sc);k=E.sha(f)
   n=np.linalg.norm(f,axis=1,keepdims=True)
   x=f/np.maximum(n,1e-24)
   mu=x.mean(0,dtype='f8')
   cov=x.T@x/len(x)-np.outer(mu,mu)
   rank=cov.trace()**2/max(1.e-12,float(np.square(cov).sum()))
   banks.append(dict(scene=sc,method=label,sha=k,n=len(f),valid=int((n>0).sum()),
        distinct=len(np.unique(lines(f))),raw_norm_median=float(np.median(n)),angular_offset=float(mu@mu),effective_rank=rank))
   del n,x,f
  write(dst/'a11_banks.csv',banks)
  gc.collect()
if __name__=='__main__':run()
