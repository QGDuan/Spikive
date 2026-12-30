"""Convert official PINHOLE models to V32 coordinates without using any registered points.
Only camera poses of the locked training split enter the fit. Image measurements are seeked over.
"""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import numpy as np,json,csv,hashlib,struct,os,sys,zlib,time
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist
from scipy.optimize import least_squares
from fetch import five,P,S,out
D=P.parents[1]/'data';A=P.parents[2]/'gsn-v29'
cfg=json.loads((D/'calibration.json').read_text());split=json.loads((A/'upgrade/metrics/train.json').read_text())
other=json.loads((A/'frontier/objects/unused.json').read_text());oldpath=Path((_sp_data + '/gsn-v26/sam2'))
def sha(x):
 if isinstance(x,Path):x=x.read_bytes()
 return hashlib.sha256(x).hexdigest()
def save(path,v):
 tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(v,indent=1,allow_nan=False,ensure_ascii=False));tmp.replace(path)
def write_csv(path,rows):
 with path.open('w',encoding='utf8',newline='')as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(folder):
 with (folder/'cameras.bin').open('rb')as f:
  count,cid,model,w,h,fx,fy,cx,cy=struct.unpack('<QiiQQ4d',f.read())
  assert count==1 and model==1
 poses={}
 with (folder/'images.bin').open('rb')as f:
  count=struct.unpack('<Q',f.read(8))[0]
  for _ in range(count):
   row=struct.unpack('<i7di',f.read(64));assert cid==row[-1]
   name=bytearray()
   while (c:=f.read(1))!=b'\0':
    if not c:raise IOError('unexpected EOF')
    name+=c
   name=name.decode();assert name not in poses
   R=Rotation.from_quat(np.roll(row[1:5],-1)).as_matrix();t=np.array(row[5:8])
   n=struct.unpack('<Q',f.read(8))[0];f.seek(n*24,1)
   poses[name]=dict(id=int(row[0]),R=R,T=t,C=-R.T@t)
  assert f.tell()==(folder/'images.bin').stat().st_size
 return poses,(w,h),(fx,fy,cx,cy)
def basis(c):
 R=np.array(c['R']).reshape(3,3);t=np.array(c['T'])
 return R,-R.T@t
def arrays(rows):return tuple(np.stack(x)for x in zip(*rows))
def unpack(x):
 return np.exp(x[0]),Rotation.from_rotvec(x[1:4]).as_matrix(),x[4:]
def fit(official,legacy,idx):
 # Inputs contain training names ONLY; no test/unused metadata is passed.
 ro,co=arrays([basis(official[k])for k in idx]);rl,cl=arrays([basis(legacy[k])for k in idx]);n=len(ro)
 assert n>=4
 scale_n=float(np.median(np.linalg.norm(cl-np.median(cl,axis=0),axis=1)));assert scale_n>1e-10
 A=np.sum(rl.transpose(0,2,1)@ro,axis=0);u,d,v=np.linalg.svd(A)
 Q=u@np.diag([1,1,np.linalg.det(u@v)])@v
 a=pdist(co);b=pdist(cl);valid=(a>1e-10)&(b>1e-10);s=np.median(b[valid]/a[valid])
 t=np.median(cl-(co@Q.T)*s,axis=0);state=np.r_[np.log(s),Rotation.from_matrix(Q).as_rotvec(),t]
 def residual(z):
  s,Q,t=unpack(z)
  return np.c_[(s*(co@Q.T)+t-cl)/scale_n,(ro@Q.T-rl).reshape(n,9)/np.sqrt(2)]
 weights=np.ones(n)
 for _ in range(10):
  result=least_squares(lambda z:(residual(z)*np.sqrt(weights[:,None])).ravel(),state,method='lm',max_nfev=100,ftol=1e-12,xtol=1e-12)
  state=result.x;norm=np.linalg.norm(residual(state),axis=1);cut=max(1e-8,2.3849*np.median(norm))
  weights=1/(1+(norm/cut)**2)
 scale,Q,t=unpack(state)
 return float(scale),Q,t,scale_n,weights
def map_pose(c,transform):
 scale,Q,b,*_=transform
 R=c['R']@Q.T;T=scale*c['T']-R@b;C=scale*Q@c['C']+b
 assert np.linalg.norm(-R.T@T-C)<1e-8 and abs(np.linalg.det(R)-1)<1e-8
 return R,T,C
def angle(r):
 return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))
def summaries(rows):
 keys=['angle_deg','axis_deg','center_world','center_over_radius_pct','trans_parallax_deg_2r','proj_1r_px864','proj_2r_px864','proj_4r_px864','proj_2r_px_native']
 out=dict(n=len(rows))
 for k in keys:
  x=[r[k]for r in rows if np.isfinite(r[k])]
  if x:out[k]=dict(zip(('p50','p90','p95','max'),np.percentile(x,[50,90,95,100]).tolist()))
 return out
def measure(name,off,old,t,K,size):
 R,T,C=map_pose(off,t);r,c=basis(old);d=C-c;radius=t[3]
 local=r@d
 shift=np.degrees(np.arctan2(np.linalg.norm(local[:2]),2*radius-local[2]))
 out=dict(name=name,angle_deg=angle(R@r.T),axis_deg=float(np.rad2deg(np.arccos((R[2]@r[2]).clip(-1,1)))),center_world=float(np.linalg.norm(d)),center_over_radius_pct=float(np.linalg.norm(d)/radius*100),trans_parallax_deg_2r=float(shift))
 # Parallax proxies on 3x3 full, centered synthetic rays. No observations, sparse or dense points.
 p=np.array([(x,y)for x in [-.25,0,.25] for y in [-.25,0,.25]])*size
 rays=np.c_[p/np.array(K[:2]),np.ones(len(p))]
 for a in [1,2,4]:
  q=(c-C)@R.T+(a*radius)*(rays@r@R.T)
  assert (q[:,2]>0).all(),(name,q[:,2])
  err=np.linalg.norm(q[:,:2]/q[:,2:]*K[:2]-p,axis=1)
  out['proj_%dr_px864'%a]=float(np.median(err)*864/size[0])
  if a==2:out['proj_2r_px_native']=float(np.median(err))
 return out
def read_index(s,folder,rawidx,prefix):
 mat=np.load(P/(s+'_poses.npy'),allow_pickle=False)
 names=sorted(m[len(prefix)+7:] for m in rawidx if m.startswith(prefix+'images/') and m.lower().endswith(('.jpg','.png','.jpeg')))
 with (folder/'cameras.bin').open('rb')as f: count,cid,model,w,h,fx,fy,cx,cy=struct.unpack('<QiiQQ4d',f.read())
 assert len(names)==len(mat) and np.max(np.abs(mat[:,:,4]-[h,w,fx]))<1e-5
 poses={}
 for i,n in enumerate(names):
  c=mat[i,:,3];r=np.stack((mat[i,:,1],mat[i,:,0],-mat[i,:,2]),axis=0)
  assert np.linalg.norm(r@r.T-np.eye(3))<1e-7 and abs(np.linalg.det(r)-1)<1e-7
  poses[n]=dict(id=None,R=r,T=-r@c,C=c)
 return poses,(w,h),(fx,fy,cx,cy)
def one(s,provisional=False):
 folder=out/s;dest=(P/'preview'/s if provisional else P/s);dest.mkdir(exist_ok=True,parents=True)
 group='tnt'if s in ['Truck','Train']else'mip'
 rawidx=json.loads((S/(group+'_index.json')).read_text())
 prefix=('tandt/'if group=='tnt'else'')+s.lower()+'/'
 for fn in (['cameras.bin'] if provisional else ['images.bin','cameras.bin']):
  actual=folder/fn;spec=rawidx[prefix+'sparse/0/'+fn]
  assert actual.stat().st_size==spec['bytes'] and zlib.crc32(actual.read_bytes())==spec['crc']
 official,size,K=read_index(s,folder,rawidx,prefix) if provisional else read(folder);w,h=size
 key='d_'+s;sp=split[key];old=json.loads((oldpath/s/'camera.json').read_text())
 old_cams={**old['cameras'],**other[key]};release=D/key/'camera_final.json';final=json.loads(release.read_text());assert final['finished']
 assert cfg[s]['camera_sha']==sha(release)
 protected=sorted(sp['held']+sp['unused'])
 assert set(map(int,old_cams))==set(sp['train']+protected)
 # Resolve original IDs without replacing source data or changing any withheld index.
 localfiles=sorted(f.name for f in Path(cfg[s]['root']).iterdir()if f.suffix.lower()in ['.jpg','.jpeg','.png'])
 names={c['name']:int(k)for k,c in old_cams.items()};local_order={n:i for i,n in enumerate(localfiles)}
 for n in localfiles:
  if n not in names:names[n]=10000+local_order[n]
 official_only=sorted(set(official)-set(localfiles))
 for i,n in enumerate(official_only):names[n]=10000+len(localfiles)+i
 assert len(set(names.values()))==len(names)
 missing=sorted(set(localfiles)-set(official))
 fit_ids=set(sp['train']+list(map(int,final['cameras'])))
 assert fit_ids==set(map(int,cfg[s]['train'])) and fit_ids.isdisjoint(protected)
 fit_legacy={cfg[s]['train'][str(i)]:old_cams[str(i)]if i<10000 else final['cameras'][str(i)]for i in fit_ids}
 assert all(names[n]in fit_ids for n in fit_legacy)
 train_keys=sorted(set(fit_legacy)&set(official))
 train_off={n:official[n]for n in train_keys}
 train_old={n:fit_legacy[n]for n in train_keys};assert not {names[n]for n in train_keys}&set(protected)
 train_hash=sha(json.dumps([(n,names[n],train_old[n]['R'],train_old[n]['T'],train_off[n]['R'].ravel().tolist(),train_off[n]['T'].tolist())for n in train_keys],separators=(',',':')).encode())
 trans=fit(train_off,train_old,train_keys)
 scale,Q,b,radius,weights=trans
 transform=dict(scene=s,source='official',target='V32',unit='current scene world units',training_hash=train_hash,training_ids=sorted(names[n]for n in train_keys),scale=scale,Q=Q.tolist(),offset=b.tolist(),radius=radius,
 formula='X_current=scale*Q@X_official+offset. R_current=R_official@Q.T. T_current=scale*T_official-R_current@offset.')
 save(dest/'similarity.json',transform)
 # Contiguous four-fold sensitivity, using training references only.
 cv={}
 for j,hold in enumerate(np.array_split(np.asarray(train_keys),4)):
  seq=[str(n)for n in hold];keep=sorted(set(train_keys)-set(seq))
  dual=fit(train_off,train_old,keep)
  for n in seq:
   assert n not in keep
   cv[n]=dict(fold=j,**measure(n,train_off[n],train_old[n],dual,K,size))
 write_csv(dest/'blocked_cv.csv',[cv[n]for n in train_keys])
 fitweights=dict(zip(train_keys,weights))
 residuals=[];cams={};index=[];categories=collections.defaultdict(list)
 for nm in sorted(names):
  idx=names[nm]
  tag='held' if idx in sp['held']else 'unused' if idx in sp['unused']else 'original' if idx in sp['train'] else 'final' if idx in fit_ids else 'official_only' if nm in official_only else 'recovered'
  present=nm in official
  index.append(dict(scene=s,view=idx,raw_name=nm,source_id=official[nm]['id']if present else '',kind=tag,used_for_fit=int(nm in train_old),registered=int(present),local_index0=local_order.get(nm,''),member=prefix+'images/'+nm))
  if not present:continue
  assert prefix+'images/'+nm in rawidx,nm
  R,T,C=map_pose(official[nm],trans);R=R.reshape(-1).tolist()
  c=dict(view=idx,R=R,T=T.tolist(),K=list(K),size=list(size),name=nm,raw_name=nm,official_image_id=official[nm]['id'],official_member=prefix+'images/'+nm,path=str(folder/'images'/nm),kind=tag,fit=nm in train_old,crc32=rawidx[prefix+'images/'+nm]['crc'])
  cams[str(idx)]=c;categories[tag].append(idx)
  if idx in fit_ids or idx in protected:
   prior=train_old[nm]if idx in fit_ids else old_cams[str(idx)]
   residuals.append(dict(scene=s,view=idx,kind=tag,fit_weight=float(fitweights[nm])if nm in fitweights else '',**measure(nm,official[nm],prior,trans,K,size)))
 train=sorted(set(map(int,cams))-set(protected));assert not set(train)&set(protected)
 for v in protected:assert str(v)in cams,(s,v,'missing protected pose')
 fit_train=transform['training_ids']
 new=sorted(set(train)-fit_ids)
 outcam=dict(scene=s,base=str(folder/'images'),registered=len(cams),cameras=cams,train=train,held=sorted(sp['held']),unused=sorted(sp['unused']),original_train=sorted(sp['train']),fit_train=fit_train,added_train=new,source_only=official_only,missing_local_poses=missing,not_used_for_fit=sorted(set(map(int,cams))-set(fit_train)),camera_model='PINHOLE',native_size=list(size),native_K=list(K),listing_source='poses_index' if provisional else 'images.bin',image_sha256=sha(P/(s+'_poses.npy')) if provisional else sha(folder/'images.bin'),camera_sha256=sha(folder/'cameras.bin'),source_transform_sha=sha(dest/'similarity.json'),finished=True)
 write_csv(dest/'index.csv',index);write_csv(dest/'residuals.csv',residuals)
 metrics=dict(scene=s,n_local=len(localfiles),registered=len(cams),train=len(train),held=len(sp['held']),unused=len(sp['unused']),fit_excludes=sorted(set(fit_legacy)-set(train_old)),new=len(new),fit=summaries([r for r in residuals if r['view']in fit_ids]),original=summaries([r for r in residuals if r['kind']=='original']),final_only=summaries([r for r in residuals if r['kind']=='final']),blocked_cv=summaries(list(cv.values())),held_eval=summaries([r for r in residuals if r['kind']=='held']),unused_eval=summaries([r for r in residuals if r['kind']=='unused']),protected_eval=summaries([r for r in residuals if r['view']in protected]),scale=scale,radius=radius)
 save(dest/'metrics.json',metrics);save(dest/'camera.json',outcam)
 print(s,len(cams),len(train),len(train_keys),len(new),len(missing),round(scale,5),*[round(metrics['fit'][k]['p50'],4)for k in ['angle_deg','center_over_radius_pct','proj_2r_px864']],flush=True)
 return metrics
import collections
if __name__=='__main__':
 for s in sys.argv[1:] or five:
  if (out/s/'images.bin').exists():one(s)
