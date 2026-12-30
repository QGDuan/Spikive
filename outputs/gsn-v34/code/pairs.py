"""Register every legacy camera and source ray with its actual image. Separate position-only diagnostics."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import json,csv,numpy as np,sys
from pathlib import Path
from PIL import Image
H=Path(__file__).resolve().parents[1];O=H.parent;N=O/'gsn-v33';A=O/'gsn-v32';Z=O/'gsn-v29';P=O.parent
D=Path((_sp_data + '/gsn-v24/ssd/sfm'))
X=H/'paired';X.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_bytes())
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False));tmp.replace(p)
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
orig=read(O/'gsn-v23/objects/cameras.json')
old={s:{c['view']:c for c in r}for s,r in orig.items()}
seeds=read(N/'judge/legacy/seeds.json')
names=dict(Horse='horse',Truck='truck',garden='garden',scan97='scan97',dtu_24='scan24',room='room',bonsai='bonsai',scan24='scan24')
def rt(c):return np.array(c['R']).reshape(3,3),np.array(c['T'])
def centre(c):r,t=rt(c);return -r.T@t
def matrix(d):
 im=colmap.read_images_binary(d/'images.bin');cam=colmap.read_cameras_binary(d/'cameras.bin')
 return {q.name:(q,cam[q.camera_id]) for q in im.values()}
def check(m,c):
 cam,cal=m
 assert np.allclose(cam.qvec2rotmat().ravel(),c['R'],atol=1e-7,rtol=0)
 assert np.allclose(cam.tvec,c['T'],atol=1e-7,rtol=0)
 assert cal.model=='SIMPLE_RADIAL' and len(cal.params)==4
 return [cal.width,cal.height,*cal.params.tolist()]
def fit(known):
 # Rotation of calibrated camera frames remains observable even for near-planar camera paths.
 a,b=zip(*known);ca=np.stack([centre(c)for c in a]);cb=np.stack([centre(c)for c in b])
 x=np.mean([rt(c1)[0].T@rt(c0)[0]for c0,c1 in known],axis=0);u,_,v=np.linalg.svd(x);q=u@v
 assert np.linalg.det(q)>0
 da=(ca-ca.mean(0))@q.T;db=cb-cb.mean(0);scale=np.sum(da*db)/np.sum(da*da)
 off=cb.mean(0)-scale*q@ca.mean(0);assert scale>0
 def transform(c):
  r=rt(c)[0]@q.T;t=-r@(scale*q@centre(c)+off)
  return dict(c,R=r.flatten().tolist(),T=t.tolist())
 drift=np.linalg.norm(db-scale*da,axis=1)
 residual=np.array([np.linalg.norm(centre(transform(a))-centre(b))for a,b in known])
 assert np.allclose(drift,residual)
 return transform,dict(pairs=len(known),scale=float(scale),median=float(np.median(drift)),radius=float(np.median(np.linalg.norm(db,axis=1))),rotation=q.tolist(),translation=off.tolist())
def mapping(m,x,y):
 # Pixel centres. Coordinates belong to the same raw photo even though the reconstructions live in different worlds.
 a=m['old'];b=m['new']
 if not m['warp']:return x,y
 w,h,f,u,v,k=m['radial0'];fx,fy,cx,cy=a['K']
 i=(x+.5-cx)/fx;j=(y+.5-cy)/fy
 g=f*(1+k*(i*i+j*j))
 xx=(u+g*i)/w;yy=(v+g*j)/h
 bw,bh=b['size']
 if m['radial1'] is None:return xx*bw-.5,yy*bh-.5
 w,h,f,u,v,k,l=m['radial1'];fx,fy,cx,cy=b['K']
 i=(w*xx-u)/f;j=(h*yy-v)/f;d=i*i+j*j;z=1.
 for _ in range(12):z=1/(1+k*d*z*z+l*d*d*z**4)
 assert np.max(np.abs(z*(1+k*d*z*z+l*d*d*z**4)-1))<1e-7
 return fx*i*z+cx-.5,fy*j*z+cy-.5
def get(s):return {int(k):v for k,v in read(X/'cameras'/(s+'.json')).items()}
def make(s):
 k=names[s];tag='d_'+s;group=[r for r in rows(N/'source/crossviews.csv')if r['extension']==tag]
 assert len(group)==len(old[k])
 cfg=read(N/'current'/tag/'input.json');allcams=dict(cfg['cameras'])
 if s in ('scan24','dtu_24','scan97'):
  e=read(N/'runtime/maps'/s/'camera.json')
  for t in cfg['held']:
   allcams[str(t)]=e['cameras'][str(t)]
 else:allcams.update(read(A/'metrics/calibrated'/s/'tested.json'))
 if k!='scan24':table=matrix((P/'work/interactive/scenes'/k/'scene').resolve().parent/'sparse/0')
 if k=='scan97':map2=matrix(D/s/'maps/0')
 angles={};pairs=[];raw=[]
 for r in group:
  v=int(r['original_id']);a=old[k][v];b=None
  if r['new_status']!='absent':
   b=allcams[r['new_id']];assert r['source']==b['name']
   if r['new_status']=='train' and r['original_status']=='train':pairs.append((a,b))
   if b.get('model'):assert r['raw_sha']==b['file_sha']
  raw.append((v,r,a,b))
 transform,err=fit(pairs)
 # For diagnostics only. Test by leave-one-camera-out alignment in the training intersection.
 leave=[]
 if s in ('scan24','scan97'):
  for i,(c0,c1)in enumerate(pairs):
   fn,_=fit(pairs[:i]+pairs[i+1:]);p=fn(c0);r1,t1=rt(c1);r0,t0=rt(p)
   size=err['radius'];xy=np.array([[x,y,1.]for x in (-.22,0.,.22)for y in (-.16,0.,.16)])
   world=(xy*size-t1)@r1
   uv=world@r0.T+t0;norm=uv[:,:2]/uv[:,2:]-xy[:,:2]
   leave.append(float(np.median(np.linalg.norm(norm*np.array(c0['K'][:2]),axis=1))))
  err['loo_landmark_proxy']=[float(np.median(leave)),float(np.max(leave))]
 write(X/'registration'/(s+'.json'),err)
 for v,r,a,b in raw:
  missing=b is None
  sim=missing or s=='scan24'
  if missing or sim:b=transform(a)
  mode='sim3' if sim else 'same_rectified' if s=='dtu_24' else 'same_photo'
  im=Image.open(r['raw_path'])
  lens0=lens1=None
  if mode=='same_photo':
   lens0=check(table[r['original_file']],a)
   if k=='scan97':lens1=[*check(map2[r['source']],b),0.]
   elif b['model']=='RADIAL':
    f,k1,k2=b['calibrated_params'];u,h=im.size
    lens1=[u,h,f,u/2.,h/2.,k1,k2]
   else:assert b['model']=='PINHOLE'
  if mode=='same_rectified':
   s0=np.array(a['size']*2);s1=np.array(b['size']*2)
   assert np.allclose(np.array(a['K'])/s0,np.array(b['K'])/s1,atol=1e-7,rtol=0)
   assert np.allclose(a['R']+a['T'],b['R']+b['T'],atol=1e-7)
  t=dict(b,view=v,K=(np.array(b['K'])*np.array(a['size']*2)/np.array(b['size']*2)).tolist(),size=a['size'])
  t={p:t[p]for p in ['view','K','size','R','T']}
  assert np.allclose(np.array(t['size'])/2,t['K'][2:])
  angles[v]=dict(scene=s,core=k,mode=mode,warp=mode=='same_photo',raw=r['source'],sha=r['raw_sha'],old=a,new=t,radial0=lens0,radial1=lens1,
    core_role=r['original_status'],new_role=r['new_status'],native=int(r['in_new_feature_train']),new_id=r['new_id'])
 write(X/'cameras'/(s+'.json'),angles)
 qs=[]
 for q in seeds[k]:
  v=int(q['src']);m=angles[v];i,j=mapping(m,float(q['x']),float(q['y']))
  assert 0<=i<m['new']['size'][0] and 0<=j<m['new']['size'][1]
  qs.append(dict(q=int(q['q']),old=q['seed'],src=v,x=i,y=j,x0=int(q['x']),y0=int(q['y']),mode=m['mode']))
 write(X/'rays'/(s+'.json'),qs)
 print(s,len(group),len(qs),sum(q['mode']=='sim3'for q in qs),err.get('loo_landmark_proxy'),flush=True)
if __name__=='__main__':
 sys.path.insert(0,str(P/'work/interactive/corrected'))
 from libs.colmap import colmap
 for s in names:make(s)
