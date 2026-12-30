"""Reobserve frozen SAM2 at the actual final disk footprints. No labels, prompts, masks or evaluation frames."""
from base33 import *
sys.path[:0]=[str(A/'code'),str(G/'core/gsn_features')]
import optics32 as op
from sam_family import SAM2
from optics32 import cv2,torch,F,raster,rs,from_tensor,tensor
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
@lru_cache(maxsize=2)
def moments(w,h):
 u=(torch.arange(w,device='cuda')+.5)/w;v=(torch.arange(h,device='cuda')+.5)/h
 return torch.stack([torch.ones((h,w),device='cuda'),u.expand(h,-1),v[:,None].expand(-1,w)])
def optical(m,c):
 w,h=c['size']; cfg=rs(c)
 colors=torch.ones_like(m.xyz,requires_grad=True)
 y,_,aux=raster.GaussianRasterizer(raster_settings=cfg)(means3D=m.xyz,means2D=m.dummy,colors_precomp=colors,opacities=m.op.detach().sigmoid(),scales=m.radius.detach().exp(),rotations=F.normalize(m.quat.detach(),dim=1))
 g=torch.autograd.grad(y,colors,grad_outputs=moments(w,h))[0]
 mass=g[:,0].clamp_min(0)
 err=(mass.sum()/aux[1].detach().sum()-1).abs()
 if err>=.001:
  # Large single surfels can sum over 400k fragment weights. For any such failure,
  # spread atomic additions over interleaved subgrids, then reduce in float64.
  y,_,aux=raster.GaussianRasterizer(raster_settings=cfg)(means3D=m.xyz,means2D=m.dummy,colors_precomp=colors,opacities=m.op.detach().sigmoid(),scales=m.radius.detach().exp(),rotations=F.normalize(m.quat.detach(),dim=1))
  for stride in [2,4,8]:
   accumulator=torch.zeros_like(g,dtype=torch.float64)
   for i in range(stride):
    for j in range(stride):
     grad=torch.zeros_like(y);grad[:,i::stride,j::stride]=moments(w,h)[:,i::stride,j::stride]
     accumulator+=torch.autograd.grad(y,colors,grad_outputs=grad,retain_graph=True)[0]
   g=accumulator.float();mass=g[:,0].clamp_min(0);err=(mass.double().sum()/aux[1].detach().double().sum()-1).abs()
   if err<.001:break
  print('alpha retry',c['view'],stride,float(err),flush=True)
 return mass,(g[:,1:]/mass[:,None].clamp_min(1.e-10)).clamp(0,1),err
class Frozen:
 def __init__(self):
  self.net=SAM2('cuda')
  self.check=sha(Path(self.net.checkpoint).read_bytes())
  assert self.check=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
  assert not self.net.model.training and not any(p.requires_grad for p in self.net.model.parameters())
  def hook(m,args,out):self.raw=out['vision_features'][0].clone()
  self.net.model.image_encoder.register_forward_hook(hook)
 @torch.no_grad()
 def extract(self,rgb):
  out=self.net.extract(rgb)
  return self.raw.permute(1,2,0).contiguous(),[F.normalize(out[k],dim=0)for k in ('native','encoder')]
def capture(s):
 if s in order:
  d=A/'accurate'/s;q=read(d/'input.json');_,spec=op.prepare(s,True)
  return d,q,spec,lambda i:op.sensor(s,spec[i],q['max_width'])
 d=U/'long'/s;p,cams=op.read_plan(s);cfg=op.CONFIG['d_'+s];spec={i:cams[i]for i in cfg['train']}
 frames=op.calibrated(s,cams,p,spec)
 spec0={str(i):dict(f[2],rgb_sha=sha(f[1]))for i,f in frames.items()}
 q=dict(scene=s,train=sorted(spec),held=cfg['held'],unused=cfg['unused'],cameras=spec0)
 write(N/'metrics/cameras'/f'{s}.json',q)
 return d,q,spec,lambda i:(frames[i][1],spec0[str(i)])
def encode(s,net):
 start=time.monotonic();d,q,spec,frame=capture(s)
 ids=sorted(spec)
 assert set(ids)==set(q['train']) and not set(ids)&set(q['held']+q['unused'])
 basis=np.load(D/s/'basis.npz');assert str(basis['checkpoint'])==net.check
 W=tensor(basis['W']); dc=W@tensor(basis['mu'])
 m=op.Scene(d/'sam2.ply');n=m.n
 out=B/'observations'/s;out.mkdir(exist_ok=True,parents=True)
 sums=torch.zeros((2,n,32),device='cuda');mass=torch.zeros((2,n),device='cuda');count=torch.zeros_like(mass,dtype=torch.int32)
 top=torch.zeros((n,4),device='cuda');idx=torch.full_like(top,-1,dtype=torch.int32)
 raw_cache=B/'cache'/s;raw_cache.mkdir(exist_ok=True,parents=True)
 records=[];cv2.setNumThreads(1)
 with ThreadPoolExecutor(max_workers=4) as ex:
  def load(i):return ex.submit(frame,i)
  pending=[load(i)for i in ids[:4]]
  for a,i in enumerate(ids):
   rgb,c=pending.pop(0).result()
   if a+4<len(ids):pending.append(load(ids[a+4]))
   assert c==q['cameras'][str(i)],(c,q['cameras'][str(i)])
   raw,fields=net.extract(rgb)
   weight,uv,err=optical(m,c)
   active=torch.where(weight>0)[0];u=uv[active]
   grid=(2*u-1)[None,None]
   def sample(v,w):
    t=torch.einsum('dc,chw->dhw',w,v)
    return F.grid_sample(t[None],grid,align_corners=False,padding_mode='border')[0,:,0].T
   target=F.normalize(sample(fields[0],W[:,:32])+sample(fields[1],W[:,32:])-dc,dim=1)
   h=int(a%5==0)
   wa=weight[active]
   # split before aggregating, not by scene. exact compositing mass, never vote behind an occluder.
   sums[h,active]+=wa[:,None]*target
   mass[h,active]+=wa; count[h,active]+=1
   pos=(u*64).int().clamp(0,63)
   code=i*4096+pos[:,1]*64+pos[:,0]
   rows,slots=top[active].min(1)
   keep=wa>rows;ar=active[keep];ac=slots[keep]
   top[ar,ac]=wa[keep];idx[ar,ac]=code[keep]
   arr=from_tensor(raw)
   np.save(raw_cache/f'{i}.npy',arr,allow_pickle=False)
   r=dict(id=i,check=h,visible=len(active),rgb=c['rgb_sha'],raw=sha(arr),alpha_relative=float(err))
   assert r['alpha_relative']<.001,r
   records.append(r)
   if a%40==0:print(s,a,len(ids),len(active),round(time.monotonic()-start,2),r['alpha_relative'],flush=True)
 x=tensor(m.base[:,61:93]);old=F.normalize(x,dim=1)
 fx,fy=F.normalize(sums,dim=2);both=(mass>0).all(0)
 now=F.normalize(sums.sum(0),dim=1)
 seen=(mass>0).any(0);now[~seen]=x[~seen]
 g=torch.as_tensor(np.fromfile(d/'birth.u8','u1'),device='cuda').long() if s in order else torch.zeros(n,dtype=torch.long,device='cuda')
 g[len(ply(D/s)):]+=1
 dot=lambda a,b:(a*b).sum(1)
 legacy=dot(old,fy);new=dot(fx,fy)
 def row(sel):
  b=sel&both
  return dict(n=int(sel.sum()),seen=int((seen&sel).sum()),cross=int(b.sum()),old=float(legacy[b].mean()),reobserved=float(new[b].mean()),improved=float((new[b]>legacy[b]).float().mean()))
 summary={label:row(sel)for label,sel in zip(['all','base','split','stereo','sparse'],[g>=0,g==0,g==1,g==2,g==3]) if (sel&both).any()}
 np.savez(out/'field.npz',feature=from_tensor(now),weight=from_tensor(top),code=from_tensor(idx),count=from_tensor(count.sum(0)),mass=from_tensor(mass.sum(0)))
 assert torch.isfinite(now).all()
 write(N/'metrics'/f'{s}.json',dict(scene=s,checkpoint=net.check,ply=read(d/'sam2.json')['ply_sha'],basis=sha((D/s/'basis.npz').read_bytes()),feature=sha(from_tensor(now)),seconds=time.monotonic()-start,summary=summary,views=records))
 print(s,summary,flush=True)
if __name__=='__main__':
 net=Frozen()
 for s in sys.argv[1:]or order:
  if not (N/'metrics'/f'{s}.json').exists():
   encode(s,net);torch.cuda.empty_cache()
