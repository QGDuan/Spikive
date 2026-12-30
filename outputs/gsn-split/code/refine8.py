"""Training-only moment fit + spatially aligned teacher readout and surface-weighted multiview transfer."""
import os,sys
from pathlib import Path
from base8 import *
import grid7
import torch
import torch.nn.functional as F
from PIL import Image
from input5_geometry import workspace
def read_grid(name,sc,v,assessment=False):
 subset='test' if assessment else 'train'
 assert v in plan[sc][subset]
 where=TMP/('assessment' if assessment else 'grids')/name/sc/f'{v}.npz'
 with np.load(where)as z:
  native=torch.from_numpy(z['native'].astype('f4'))
  encoder=torch.from_numpy(z['encoder'].astype('f4')) if name in ('sam1','sam2') else None
  size=list(map(int,z['rgb'][:2]));sha=z['sha'].item()
 return native,encoder,size,sha
def unit(x):return F.normalize(x,dim=0)
def fit_pca(name):
 dest=MODELS/f'{name}_projection.npz'
 if dest.exists():return np.load(dest)
 # Each training view contributes equally to the uncentered second moment.
 total=first=None;n=0;frames=[]
 for sc,d in plan.items():
  for v in d['train']:
   native,enc,_,_=read_grid(name,sc,v)
   def sample(x):
    _,h,w=x.shape
    g=(torch.arange(32)+.5)/32
    return unit(x[:,(g*h).long()[:,None],(g*w).long()].flatten(1))
   a=sample(native)
   if enc is not None:a=torch.cat((a,sample(enc)))
   a=a.double()
   if total is None:
    total=torch.zeros((len(a),len(a)),dtype=a.dtype);first=total[0].clone()
   total+=a@a.T;first+=a.sum(1);n+=a.shape[1]
   frames.append([sc,v])
 mean=first/n
 c=total/n-torch.outer(mean,mean)
 L,P=torch.linalg.eigh(c)
 L=L.flip(0);P=P.flip(1)
 # Symmetric compromise between unscaled PCA and full whitening. The
 # ridge is mean discarded variance from training, never test AP or IoU.
 W=P[:,:32].T/(L[:32,None]+L[32:].clamp_min(0).mean()).pow(.25)
 assert len(frames)==120 and torch.isfinite(W).all()
 np.savez(dest,mean=mean.float().numpy(),W=W.contiguous().float().numpy(),spectrum=L.numpy(),ratio=float(L[:32].sum()/L.sum()),frames=frames)
 return np.load(dest)
def resize(x,size,mode='bilinear'):
 return F.interpolate(x[None],size=tuple(size),mode=mode,**({} if mode=='area' else {'align_corners':False}))[0]
def guided(z,rgb):
 # Each fine pixel attends to four adjacent tokens. A spatial bilinear prior
 # is reweighted by RGB agreement with the corresponding patch. Estimate
 # noise from RGB reconstruction by coarse tokens on the same input.
 h,w=z.shape[1:]
 size=(4*h,4*w)
 low=resize(rgb,(h,w),'area');hi=resize(rgb,size,'area')
 scale=(hi-resize(low,size)).square().sum(0).mean().clamp_min(1./255**2)
 y=(torch.arange(4*h)+.5)*.25-.5;x=(torch.arange(4*w)+.5)*.25-.5
 yy=y.floor().long();xx=x.floor().long()
 result=0;den=0
 for dy in range(2):
  for dx in range(2):
   iy=(yy+dy).clamp(0,h-1);ix=(xx+dx).clamp(0,w-1)
   index=(slice(None),iy[:,None],ix)
   prior=(1.-(yy+dy-y).abs())[:,None]*(1.-(xx+dx-x).abs())
   dist=(hi-low[index]).square().sum(0)
   # Rational kernel keeps finite support for high-contrast microstructure.
   weight=prior*scale/(scale+dist)
   result=result+z[index]*weight
   den=den+weight
 return result/den.clamp_min(1.e-15)
def representation(name,sc,v,basis,assessment=False):
 f,enc,size,sha=read_grid(name,sc,v,assessment)
 W=torch.from_numpy(basis['W']);mu=torch.from_numpy(basis['mean'])
 def project(x,ix):
  return (W[:,ix]@(unit(x).flatten(1)-mu[ix,None])).reshape(32,*x.shape[1:])
 if enc is not None:
  a=project(f,slice(32))
  z=a+resize(project(enc,slice(32,None)),a.shape[1:])
 else:
  with Image.open(workspace(sc)/'images_undistorted'/plan[sc]['files'][str(v)])as im:rgb=np.array(im.convert('RGB'))
  assert sha==j.digest(rgb) and list(rgb.shape[:2])==size
  z=guided(project(f,slice(None)),torch.from_numpy(rgb).float().permute(2,0,1)/255.)
 out=unit(z).contiguous()
 assert torch.isfinite(out).all()
 return out,size
def prepare(name,sc,basis):
 dest=TMP/'fields'/name;dest.mkdir(exist_ok=True,parents=True)
 p=dest/f'{sc}.npz'
 if p.is_file():return
 with np.load(TMP/f'rays/{sc}.npz') as a:
  xy=a['xy'];peak=a['peak']
  assert a['views'].tolist()==plan[sc]['train']
 surface=np.load(j.HERE/f'models/surface_{sc}.npz')['surface'].T
 n=xy.shape[1]
 first=torch.zeros((n,32));weight=torch.zeros(n);maps={};cache=[]
 for vi,v in enumerate(plan[sc]['train']):
  grid,size=representation(name,sc,v,basis)
  maps['v'+str(v)]=grid.numpy()
  ids=np.flatnonzero(peak[vi]>0)
  x=F.normalize(grid7.sample(grid,np.asarray(size),xy[vi,ids].astype('f4')),dim=1)
  # Surface quantization half-step tie mass retains support below 1/255.
  w=torch.as_tensor((surface[vi,ids].astype('f4')+.5*peak[vi,ids])/255.)
  first[ids]+=w[:,None]*x;weight[ids]+=w;cache.append((ids,x,w))
 c=F.normalize(first,dim=1)
 coherence=first.norm(dim=1)/weight.clamp_min(1.e-12)
 field=torch.zeros_like(c)
 for ids,x,w in cache:
  # A normalized dot product updates each visible camera's contribution
  # exactly once. No single-camera winner, no trainable feature vectors.
  a=w*((x*c[ids]).sum(1)-1.).exp()
  field[ids]+=a[:,None]*x
 f=F.normalize(field,dim=1).numpy()
 assert np.isfinite(f).all() and np.array_equal(np.linalg.norm(f,axis=1)>0,peak.max(0)>0)
 with p.with_suffix('.tmp').open('wb')as stream:np.savez(stream,f=f,**maps)
 p.with_suffix('.tmp').replace(p)
 rec=dict(scene=sc,teacher=name,n=n,valid=int((weight>0).sum()),coherence=float(coherence[weight>0].mean()),
          width=32,energy=float(basis['ratio']),sha=j.digest(f),min_height=min(x.shape[1]for x in maps.values()),max_height=max(x.shape[1]for x in maps.values()),min_width=min(x.shape[2]for x in maps.values()),max_width=max(x.shape[2]for x in maps.values()))
 write(dest/f'{sc}.csv',[rec]);print(rec,flush=True)
def field(sc,name,need_images=True):
 with np.load(TMP/'fields'/name/f'{sc}.npz')as z:
  f=z['f']
  verify=read(TMP/'fields'/name/f'{sc}.csv')[0]
  assert j.digest(f)==verify['sha']
  grids={v:torch.from_numpy(z[f'v{v}'])for v in plan[sc]['train']}if need_images else None
  return f,grids
if __name__=='__main__':
 torch.set_num_threads(2)
 for name in sys.argv[1:]:
  with torch.no_grad():
   basis=fit_pca(name)
   for sc in plan:prepare(name,sc,basis)
   write(MET/f'fields_{name}.csv',[read(TMP/'fields'/name/f'{sc}.csv')[0]for sc in plan])
