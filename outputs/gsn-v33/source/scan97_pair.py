"""CPU-only, post-hoc comparison of two held sensor frames. Neither camera nor images are fitted here."""
from same_photo import *
def image(p):return np.array(Image.open(p).convert('RGB'))
def load(name,vi,stage,plane,root,pin):
  images=colmap.read_images_binary(root/'images.bin')
  r=next(t for t in images.values() if t.name==name)
  rect=next(t for t in colmap.read_images_binary(pin/'images.bin').values() if t.name==name)
  camera=colmap.read_cameras_binary(root/'cameras.bin')[r.camera_id]
  assert camera.model=='SIMPLE_RADIAL'
  assert np.allclose(r.qvec2rotmat().ravel(),plane['R'],atol=1.e-10,rtol=0)and np.allclose(r.tvec,plane['T'],atol=1.e-10,rtol=0)
  assert np.allclose(rect.qvec2rotmat(),r.qvec2rotmat(),atol=1.e-10,rtol=0) and np.allclose(rect.tvec,r.tvec,atol=1.e-10,rtol=0)
  p=U/stage/'scan97';meta=read(p/'metrics.json')
  assert vi not in meta['train'] and vi in {entry['view']for entry in meta['held']}
  views=np.split(image(p/f'{vi}.png'),3,axis=1)
  assert plane['size']==list(views[0].shape[:2][::-1])
  if stage=='long8':
   assert np.array_equal(image(Path(plane['source'])),views[0])
  else:
   assert plane['rgb_sha']==sha(views[0])
   rgb=image(Path(read(D/'scan97/camera.json')['base'])/name)
   assert np.array_equal(cv2.resize(rgb,tuple(plane['size']),interpolation=cv2.INTER_AREA),views[0])
  return views,camera,plane
def backward(run,target,steps):
 # Output sample coordinates are defined on the original raw photo.
 # Each calibration interprets that same location using its own exact, archived raw sensor size.
 v,c,rect=run
 W,H=target
 fx,fy,cx,cy=rect['K']
 f,ox,oy,k=c.params
 w,h=rect['size']
 sy=(np.arange(H*steps,dtype='f8')+.5)/steps
 sx=(np.arange(W*steps,dtype='f8')+.5)/steps
 dx=(sx*c.width/W-ox)/f;dy=(sy*c.height/H-oy)/f
 r2=dx[None,:]**2+dy[:,None]**2
 a=np.ones_like(r2)
 # Solve a + k * r_d^2 * a^3 = 1 from the unmodified SIMPLE_RADIAL model.
 for _ in range(7):a-=(a+k*r2*a**3-1)/(1+3*k*r2*a*a)
 assert np.max(np.abs(a+k*r2*a**3-1))<1.e-12
 x=(cx+fx*(a*dx[None,:])-.5).astype('f4')
 y=(cy+fy*(a*dy[:,None])-.5).astype('f4')
 good=((x>=0)&(y>=0)&(x<=w-1)&(y<=h-1)).reshape(H,steps,W,steps).all(axis=(1,3))
 # Numerical area quadrature, matching subpixels on both paths.
 arrays=[cv2.resize(cv2.remap(t.astype('f4'),x,y,cv2.INTER_LINEAR),target,interpolation=cv2.INTER_AREA) for t in v]
 return arrays,good
def pair(record,w,steps):
 name=record['source'];p=Path(record['raw_path']);assert hd(p)==record['raw_sha']
 assert record['original_status']=='held' and record['new_status']=='held'
 a=int(record['original_id']);b=int(record['new_id'])
 img=image(p);height,width=img.shape[:2];target=(w,round(w*height/width))
 old=O.parent/'work/stop/more/scan97';new=SSD/'sfm/scan97'
 c=next(x for x in oldcam['scan97']if x['view']==a)
 d=read(D/'scan97/camera.json')['cameras'][str(b)]
 x=load(name,a,'long8',c,old/'sparse/0',old/'dense/sparse')
 y=load(name,b,'long',d,new/'maps/0',new/'rect/sparse')
 assert d['name']==name==Path(c['source']).name
 assert img.shape[:2]==(y[1].height,y[1].width)
 assert np.array_equal(cv2.resize(img,(x[1].width,x[1].height),interpolation=cv2.INTER_AREA),image(Path(record['old_pre_colmap_path'])))
 u,g1=backward(x,target,steps);v,g2=backward(y,target,steps)
 good=g1&g2
 gt=cv2.resize(img.astype('f4'),target,interpolation=cv2.INTER_AREA)
 def score(t):return ps(gt[good],t[good])
 n=int(good.sum())
 return dict(photo=name,source_sha=record['raw_sha'],old_view=a,expanded_view=b,w=target[0],h=target[1],subpixels=steps**2,pixels=n,coverage=n/good.size,old_rectified_gt=score(u[0]),expanded_rectified_gt=score(v[0]),old_W14=score(u[1]),old_trial_10k=score(u[2]),expanded_D26=score(v[1]),expanded_8k=score(v[2]),old_vs_expanded_8k_delta=score(v[2])-score(u[1]),common_fov_sha=sha(good),old_K_distorted=' '.join(map(str,x[1].params)),expanded_K_distorted=' '.join(map(str,y[1].params)))
if __name__=='__main__':
 rows=[]
 with (HERE/'crossviews.csv').open()as f:matches=[r for r in csv.DictReader(f)if int(r['common_test'])]
 assert len(matches)==2 and {q['source']for q in matches}=={'0023.png','0043.png'}
 for width in (512,384):
  for q in matches:
   d=pair(q,width,4);print(d,flush=True);rows.append(d)
 csvout('scan97_common_sensor.csv',rows)
