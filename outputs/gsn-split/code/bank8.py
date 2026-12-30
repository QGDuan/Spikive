"""Public demo data: visible 3D frozen vectors. No image labels or example masks."""
from refine8 import *
import io,zipfile
from scipy.ndimage import distance_transform_edt
WEB=ROOT/'interactive'
RAY=ROOT.parents[1]/'sites/gsn-ray-studio/dist'
dest=WEB/'bank';dest.mkdir(exist_ok=True)
def bank():
 meta=json.loads((RAY/'cameras6.json').read_text())
 records=[]
 for sc,d in meta.items():
  with zipfile.ZipFile(j.OUT/f'checkpoints/relief/{sc}.zip')as z:
   picks={cam['view']:np.load(io.BytesIO(z.read('samples/5500/obs/pick%d.npz'%cam['view'])))['ids']for cam in d}
  cells=[]
  for v,pick in picks.items():
   H,W=pick.shape
   h,w=np.rint(np.array([H,W])*(90./max(H,W))).astype('i4')
   yy=((np.arange(h)+.5)*H/h).astype(int);xx=((np.arange(w)+.5)*W/w).astype(int)
   iy,ix=np.meshgrid(yy,xx,indexing='ij')
   lookup=pick[iy,ix].ravel();cells.append(lookup)
   rec=dict(scene=sc,view=v,width=W,height=H,w=int(w),h=int(h),points=int((lookup>=0).sum()))
   records.append(rec)
  ids=np.concatenate(cells)
  for name in TEACHERS[1:]:
   f=field(sc,name,False)[0]
   a=f[np.maximum(ids,0)].copy();a[ids<0]=0.
   q=np.rint(a/np.abs(a).max(1,keepdims=True).clip(min=1.e-10)*127.).clip(-127,127).astype('i1')
   sim=(q*a).sum(1)/np.linalg.norm(q.astype('f4'),axis=1).clip(min=1.e-9)
   print(sc,name,len(ids),round(sim[sim>0].mean(),6),flush=True)
   q.tofile(dest/f'{sc}_{name}.bin')
  del f;gc.collect()
 (dest/'views.json').write_text(json.dumps(records,separators=(',',':')))
 assert len(records)==18
 write(MET/'bank8.csv',records)
if __name__=='__main__':bank()
