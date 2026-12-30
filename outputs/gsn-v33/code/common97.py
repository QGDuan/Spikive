"""Direct CUDA replay at matched raster resolution and output sensor support for both unseen frames."""
from check28 import *
from libs.colmap import colmap
import csv
def common_sensor(c,camera,w,h,steps=3):
 ox,oy=camera.width,camera.height
 f,cx,cy,k=camera.params
 sx=((np.arange(w*steps)+.5)*(ox/(w*steps))-cx)/f
 sy=((np.arange(h*steps)+.5)*(oy/(h*steps))-cy)/f
 krr=k*(sy[:,None]**2+sx[None,:]**2)
 a=np.ones_like(krr)
 for j in range(8):a-=(a+krr*a**3-1)/(1+3*krr*a**2)
 assert np.max(abs(a+krr*a**3-1))<1.e-10
 px,py,u,v=c['K']
 xx=np.float32(u-.5+px*a*sx[None,:]);yy=np.float32(v-.5+py*a*sy[:,None])
 inside=((xx>=0)&(xx<=w-1)&(yy>=0)&(yy<=h-1)).reshape(h,steps,w,steps).all(axis=(1,3))
 return (xx,yy,inside)
def branch(m,cam,root,name,w,h):
 imgs=colmap.read_images_binary(root/'images.bin');r=next(t for t in imgs.values() if t.name==name)
 assert np.allclose(r.qvec2rotmat().ravel(),cam['R'],atol=1.e-10,rtol=0) and np.allclose(r.tvec,cam['T'],atol=1.e-10,rtol=0)
 param=colmap.read_cameras_binary(root/'cameras.bin')[r.camera_id]
 assert param.model=='SIMPLE_RADIAL'
 cw,ch=cam['size'];fx,fy,cx,cy=cam['K']
 virtual=dict(cam,size=[w,h],K=[fx*w/cw,fy*h/ch,w/2,h/2])
 xx,yy,ok=common_sensor(virtual,param,w,h)
 with torch.no_grad():
  col,alpha=fast(m,op.setting(virtual,3))
  rgb=from_tensor(col.clamp(0,1).permute(1,2,0).contiguous())
 return cv2.resize(cv2.remap(rgb,xx,yy,cv2.INTER_LINEAR),(w,h),interpolation=cv2.INTER_AREA),ok
def comparison():
 old=op.Scene(O/'gsn-v14/ply/scan97/sam2.ply')
 ext=op.Scene(U/'long/scan97/sam2.ply')
 r0=O.parent/'work/stop/more/scan97/sparse/0';r1=B.parent/'gsn-v24/ssd/sfm/scan97/maps/0'
 data=list(csv.DictReader((N/'source/crossviews.csv').open()))
 recs=[r for r in data if int(r['common_test'])]
 assert len(recs)==2 and {r['source']for r in recs}=={'0023.png','0043.png'}
 checks=[];cv2.setNumThreads(1);root=N/'qa/common';root.mkdir(exist_ok=True,parents=True)
 for r in recs:
  name=r['source'];s0=int(r['original_id']);s1=int(r['new_id'])
  assert s0 in q['scan97']['held'] and s1 in op.CONFIG['d_scan97']['held']
  a=next(c for c in ca['scan97']if c['view']==s0);b=read(D/'scan97/camera.json')['cameras'][str(s1)]
  p=Path(r['raw_path']);assert sha(p.read_bytes())==r['raw_sha']
  truth=np.asarray(Image.open(p).convert('RGB')).astype('f4')/255
  for w,h in [(512,383),(864,646),(1554,1162)]:
   gt=cv2.resize(truth,(w,h),interpolation=cv2.INTER_AREA)
   col0,o0=branch(old,a,r0,name,w,h);col1,o1=branch(ext,b,r1,name,w,h)
   ok=o0&o1
   def score(c):return float(-10*np.log10(np.square(c[ok]-gt[ok]).mean(dtype=np.float64)))
   row=dict(file=name,w=w,h=h,old_id=s0,new_id=s1,coverage=float(ok.mean()),original=score(col0),expanded=score(col1))
   print(row,flush=True);checks.append(row)
   if w==864:
    t=np.concatenate([np.where(ok[:,:,None],v,0)for v in [gt,col0,col1]],1)
    Image.fromarray(np.uint8(t*255+.5)).save(root/name)
 write(root/'metrics.json',checks)
if __name__=='__main__':comparison()
