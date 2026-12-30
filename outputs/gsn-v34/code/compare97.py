"""Directly measure the two shared held frames of expanded Scan97 and the original release."""
from base34 import *
from common97 import branch,ca
import csv
from PIL import Image
def run():
 dirs=[N/'current/scan97',baseline('scan97'),directory('scan97','surface'),directory('scan97','sensor')]
 names=['core','before','grown','after']
 scenes=[op.Scene(d/'sam2.ply')for d in dirs]
 old=H.parent.parent/'work/stop/more/scan97/sparse/0'
 new=B.parent/'gsn-v24/ssd/sfm/scan97/maps/0'
 inputs=[r for r in csv.DictReader((N/'source/crossviews.csv').open())if int(r['common_test'])]
 prev=read(N/'qa/common/metrics.json')
 assert len(inputs)==2
 rows=[]
 for r in inputs:
  x=int(r['original_id']);y=int(r['new_id']);file=r['source']
  a=next(c for c in ca['scan97']if c['view']==x);b=read(D/'scan97/camera.json')['cameras'][str(y)]
  assert y not in read(dirs[-1]/'done.json')['train']
  p=Path(r['raw_path']);assert sha(p.read_bytes())==r['raw_sha']
  raw=np.asarray(Image.open(p).convert('RGB')).astype('f4')/255.
  for w,h in [(512,383),(864,646),(1554,1162)]:
   gt=cv2.resize(raw,(w,h),interpolation=cv2.INTER_AREA)
   ims=[];valid=[]
   for j,m in enumerate(scenes):
    im,ok=branch(m,b if j else a,new if j else old,file,w,h)
    ims.append(im);valid.append(ok)
   mask=np.stack(valid).all(axis=0)
   item=dict(file=file,w=w,h=h,area=float(mask.mean()))
   for title,im in zip(names,ims):item[title]=float(-10*np.log10(np.square(gt[mask]-im[mask]).mean(dtype=np.float64)))
   v=next(v for v in prev if v['file']==file and v['w']==w)
   assert abs(item['core']-v['original'])<.0001 and abs(item['before']-v['expanded'])<.0001
   rows.append(item)
   if w==864:
    panel=np.concatenate([np.where(mask[:,:,None],a,0)for a in (gt,ims[0],ims[1],ims[3])],1)
    Image.fromarray(np.uint8(panel*255+.5)).save(H/'figures'/file)
    print(item)
 write(H/'qa/common97.json',rows)
if __name__=='__main__':settings();run()
