"""One full-batch DC update with an inverse-training-MSE weight for each exposure.
All decisions about ray support and segmentation are already frozen."""
from rgb import *
C0=.28209479177387814
def update(s):
 tag='d_'+s;src=L/'final'/tag;dest=L/'color'/tag
 if (dest/'sam2.json').exists():return
 start=time.monotonic()
 old=read(src/'sam2.json');m=op.Scene(src/'sam2.ply')
 for p in [m.rest,m.op,m.radius,m.quat]:p.requires_grad_(False)
 top=torch.zeros_like(m.dc);bottom=top.clone();log=[]
 for i,x,c in b.frames(s):
  gt=op.image(x)
  y,a=b.fast(m,op.setting(c,3))
  res=gt-y.detach()
  loss=float(res.square().mean());mass=1/(loss+1./255**2)
  part=torch.autograd.grad(y,m.dc,res,retain_graph=True)[0]
  w=torch.autograd.grad(y,m.dc,torch.ones_like(y))[0]
  top.add_(part,alpha=mass)
  bottom.add_(w,alpha=mass)
  log.append(dict(view=i,mse=loss,mass=mass))
  del y,a,res,gt,part,w
 # Simultaneous minimizer of an additive bound using sum of transmittance weights <= 1.
 # A unit of mean ray support per channel regularizes vanishingly visible directions.
 with torch.no_grad():
  scale=C0*float(np.mean([r['mass']for r in log]))
  delta=top/(bottom.clamp_min(0.)+scale)
  m.dc.add_(delta/C0)
 assert torch.isfinite(delta).all()
 out=L/'light'/tag;out.mkdir(exist_ok=True,parents=True);a=m.export(out/'sam2.ply')
 for k in ['xyz_sha','feature_sha','n','header']:assert old[k]==a[k]
 z=np.memmap(out/'sam2.ply',dtype='<f4',mode='r',offset=a['header'],shape=(a['n'],110))
 assert np.array_equal(z[:,:6],m.base[:,:6])and np.array_equal(z[:,9:],m.base[:,9:])
 a.update(geometry_sha=sha(z[:,:61]),parent=old['ply_sha'],train_views=len(log),size=c['size'],steps=old['steps']+1,observed=old['observed'],
    role='V31 RGB final. Only three DC coefficients updated; exact same intersections and SNN inputs.')
 assert [r['view']for r in log]==read(src/'train.json')['train']
 write(out/'sam2.json',a)
 write(out/'train.json',dict(base=str(src),model=a,exposures=log,rms=float(delta.square().mean().sqrt()),
           seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20))
 dest.parent.mkdir(exist_ok=True,parents=True);out.rename(dest)
 print(s,len(log),round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
 b.settings();torch.cuda.set_per_process_memory_fraction(.18)
 for s in sys.argv[1:]or todo:update(s);torch.cuda.empty_cache()

