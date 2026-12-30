"""Through the original COLMAP calibration into exactly the registered undistorted viewport.
Frame-to-camera binding is by file, including scenes with multiple lenses."""
from base34 import *
from libs.colmap import colmap
from PIL import Image
import functools
@functools.lru_cache(maxsize=6)
def grid(w,h,fx,fy,cx,cy,W,H_,f,u,v,k):
 sx=(np.arange(w,dtype='f8')+.5-cx)/fx
 sy=(np.arange(h,dtype='f8')+.5-cy)/fy
 dist=f*(1+k*(sy[:,None]**2+sx[None,:]**2))
 xx=(sx[None,:]*dist+u-.5).astype('f4')
 yy=(sy[:,None]*dist+v-.5).astype('f4')
 good=(xx>=0)&(xx<=W-1)&(yy>=0)&(yy<=H_-1)
 return xx,yy,good
def native(s,train=True):
 model=B.parent/'gsn-v24/ssd/sfm'/s/'maps/0'
 if not model.exists():
  yield from frames(s,train);return
 names={a.name:a for a in colmap.read_images_binary(model/'images.bin').values()}
 optics=colmap.read_cameras_binary(model/'cameras.bin')
 for i,old,c in frames(s,train):
  item=names[c['name']];cam=optics[item.camera_id];assert cam.model=='SIMPLE_RADIAL'
  path=B.parents[1]/'dtu_dataset'/s/'images'/item.name
  raw=path.read_bytes();image=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
  assert image.shape[:2]==(cam.height,cam.width)
  a,b=c['size'];f,u,v,k=cam.params;w=cam.width;h=round(b*w/a)
  ix=[float(p*[w/a,h/b][j%2]) for j,p in enumerate(c['K'])]
  xx,yy,good=grid(w,h,*ix,w,cam.height,f,u,v,k)
  x=cv2.cvtColor(cv2.remap(image,xx,yy,cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB)
  # Crop the native warp symmetrically so no reflected, padded or extrapolated color is used.
  dx=max(0,int((~good[h//2]).sum()//2));dy=max(0,int((~good[:,w//2]).sum()//2))
  while not good[dy:h-dy,dx:w-dx].all():
   dx+=1;dy+=1
   assert dx<.1*w and dy<.1*h
  X=np.ascontiguousarray(x[dy:h-dy,dx:w-dx])
  yy,xx=X.shape[:2];ix[2]-=dx;ix[3]-=dy
  err=abs(cv2.resize(x,(a,b),interpolation=cv2.INTER_AREA).astype(np.float32)-old)
  view=dict(c,size=[xx,yy],K=ix,rawsha=sha(raw),raw_path=str(path),baseline=[a,b],source_size=[w,cam.height],
   source_model=cam.model,source_params=[float(d)for d in cam.params],model_camera=int(cam.id),
   crop=[dx,dy],mae=float(err.mean()),interior=float(err[12:-12,12:-12].mean()))
  yield i,X,view
if __name__=='__main__':
 cv2.setNumThreads(1)
 for s in dtu:
  for train,lab in [(True,'train'),(False,'held')]:
   a={i:dict(c,hash_out=sha(x))for i,x,c in native(s,train)}
   assert set(a)==set(read(baseline(s)/'input.json')[lab])
   write(H/f'qa/native/{lab}/{s}.json',a)
   print(s,lab,len(a),sorted({tuple(c['size'])for c in a.values()}),max(c.get('interior',0) for c in a.values()),flush=True)
