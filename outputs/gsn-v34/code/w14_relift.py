"""V14-like surface lift ablation. Same SAM2 training views as archived graph, current calibrated RGB.
No prompts, masks or class inputs. Hold the original scene-specific projection and compare, never transfer a basis."""
from base34 import *
from pathlib import Path
import ctypes as ct
from verify_field import feature
lib=ct.CDLL(str(Z/'extended/raw/optics/work/peak.so'))
lib.peaks.argtypes=[ct.c_int,ct.c_void_p,ct.c_int]+[ct.c_void_p]*5
lib.peaks.restype=None
R=H/'w14/lift'
def peaks(a,cams):
 k=len(cams);n=len(a)
 geo=np.ascontiguousarray(np.column_stack((a[:,:3],a[:,54:61])))
 mat=np.array([q['R']+q['T']+q['K']for q in cams],'f8')
 size=np.array([q['size']for q in cams],'i4')
 xy=np.full((k,n,2),-1,'i2');peak=np.zeros((k,n),'f4');hits=np.zeros(k,'i8')
 lib.omp_set_num_threads(8)
 lib.peaks(n,geo.ctypes.data,k,*(a.ctypes.data for a in (mat,size,xy,peak,hits)))
 assert np.isfinite(peak).all() and (peak>=0).all()and (peak<=1).all()
 return xy,peak
def run(s,enc):
 tag='d_'+s;out=R/(tag+'.json');dst=T/'fit'/tag
 if out.exists():return
 start=time.monotonic();root=baseline(s);b=read(root/'input.json')
 hist=read(D/s/'camera.json');ids=hist['train'];cams=[b['cameras'][str(i)]for i in ids]
 assert set(ids)<=set(b['train']) and set(ids).isdisjoint(b['held']+b['unused'])
 assert ids==read(U/'w14/plan.json')[tag]['train']
 prev=read(N/'metrics'/(s+'.json'));byid={f['id']:f for f in prev['views']}
 assert sha((root/'basis.npz').read_bytes())==prev['basis']and prev['checkpoint']==enc.check
 f=np.load(root/'basis.npz');assert list(f['views'])==ids
 W=tensor(f['W']);mu=tensor(f['mu']);dc=W@mu
 scene=directory(s,'surface')
 a=ply(scene);n=len(a);m=op.Scene(scene/'sam2.ply')
 if s in order:
  _,spec=op.prepare(s,True)
  def fetch(i):return op.sensor(s,spec[i],b['max_width'])
 else:
  p,c=op.read_plan(s);data=op.calibrated(s,c,p,ids)
  def fetch(i):return data[i][1:]
 xy,peak=peaks(a,cams)
 observations=[];sums=torch.zeros((n,32),device='cuda');mass=torch.zeros(n,device='cuda');proof=[]
 with ThreadPoolExecutor(max_workers=4)as ex:
  for j,(rgb,c)in enumerate(ex.map(fetch,ids)):
   i=ids[j];w,h=c['size']
   assert c['view']==i and sha(rgb)==cams[j]['rgb_sha']==byid[i]['rgb']
   assert all(c[k]==cams[j][k]for k in ['size','K','R','T','name'])
   raw,(native,encoder)=enc.extract(rgb)
   assert sha(from_tensor(raw))==byid[i]['raw']
   actual,_,err=optical(m,c);assert float(err)<.001
   with torch.no_grad():
    high=torch.einsum('dc,chw->dhw',W[:,32:],encoder)
    low=torch.einsum('dc,chw->dhw',W[:,:32],native)
    grid=F.normalize(low+F.interpolate(high[None],size=low.shape[-2:],mode='bilinear',align_corners=False)[0]-dc[:,None,None],dim=0)
    good=np.flatnonzero(peak[j]>0)
    uv=tensor(xy[j,good]);uv=(uv+.5)*2/tensor(np.array([w,h],'f4'))-1
    v=F.grid_sample(grid[None],uv[None,None],padding_mode='border',align_corners=False)[0,:,0].T
    v=F.normalize(v,dim=1);p=tensor(peak[j,good])
    # Continuous support and real peak. No old appearance scorer, no switched scenes.
    wt=torch.sqrt((-torch.expm1(-actual[good]))*p)+.5*p
    mass[good]+=wt;sums[good]+=wt[:,None]*v
    observations.append((good,from_tensor(v),from_tensor(wt)))
    proof.append(dict(view=i,rgb=sha(rgb),raw=byid[i]['raw'],size=[w,h],seen=len(good)))
 with torch.no_grad():
  center=F.normalize(sums,dim=1);sums.zero_()
  for ids0,v,wt in observations:
   v=tensor(v);sums[ids0]+=v*(tensor(wt)*((center[ids0]*v).sum(1)-1).exp())[:,None]
  old=tensor(a[:,61:93]);new=F.normalize(sums,dim=1);seen=mass>0;new[~seen]=old[~seen]
  assert new.isfinite().all();features=from_tensor(new)
  features.tofile(dst/'lift.f')
  parent=np.fromfile(dst/'dense.parent','i4');n0=int(parent.max())+1
  assert np.array_equal(parent[:n0],np.arange(n0))
  # Preserve the original base-neuron ordering for this control. Use each base neuron's own observation.
  features[:n0].tofile(dst/'lift.base')
  scores=[]
  for i,rgb,c in frames(s,False):
   _,grids=enc.extract(rgb);w,h=c['size']
   def interp(u):return F.interpolate(u[None],size=(h,w),mode='bilinear',align_corners=False)[0]
   truth=F.normalize(sum(interp(torch.einsum('dc,chw->dhw',p,z))for p,z in zip([W[:,:32],W[:,32:]],grids))-dc[:,None,None],dim=0)
   row=dict(view=i)
   for fieldtag,ff in [('old',old),('new',new)]:
    vec,alpha=feature(m,ff,c)
    row[fieldtag]=float(((vec*truth).sum(0)*alpha).sum()/alpha.sum())
   scores.append(row)
  assert len(scores)==4
  write(out,dict(tag=tag,n=n,n0=n0,seen=int(seen.sum()),seconds=time.monotonic()-start,encoder=enc.check,hash=sha(features),base=sha(features[:n0]),geometry=sha(a[:,:61]),cos=float((new[seen]*old[seen]).sum(1).mean()),scores=scores,train=proof))
  print(tag,len(ids),n,int(seen.sum()),*[round(np.mean([z[k]for z in scores]),5) for k in ('old','new')],round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
 settings();enc=Frozen()
 for s in (sources if len(sys.argv)==1 else sys.argv[1:]):run(s,enc);torch.cuda.empty_cache()
