"""Single active camera. Extend the V6 all-photo split with FHGS geometry and a conservative DC correction."""
from ff8 import boot,device,parameters,invariant
from fhgs8 import *
from render6_train import split
from refine8 import field
import cv2
cv2.setNumThreads(1)
DST=ROOT8/'render/multiview'
TRACK=['v5','consensus','rgb','sam1','sam2','dinov3','radio']
def edge_f1(x,y):
 def edges(z):
  arr=(z.detach().permute(1,2,0).cpu().numpy().clip(0,1)*255).round().astype('u1')
  return cv2.Canny(cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY),70,140)>0
 a,b=edges(x),edges(y)
 def hit(a,b):return (a&(cv2.dilate(b.astype('u1'),np.ones((3,3),'u1'))>0)).sum()/max(1,a.sum())
 p,r=hit(a,b),hit(b,a)
 return 2*p*r/max(p+r,1.e-10)
def one(sc,td,S,steps=240):
 t,r=boot(sc,td,S)
 from utils.training import ssim
 train,held=split(t,r)
 assert set(plan[sc]['train'])<=set(train) and set(plan[sc]['test'])<=set(held) and not set(train)&set(held)
 folder=DST/sc;folder.mkdir(exist_ok=True,parents=True)
 m=r.m;params=parameters(m);sh=m._features_rest
 baseline=[p.detach().clone()for p in params];fixed_high=sh.detach().clone()
 rgb_teacher=m._semantic
 a=np.load(V6/f'render/consensus/{sc}.npz')['delta'].astype('f4')
 delta=torch.from_numpy(a).cuda()
 centers=torch.stack([r.camera(i).camera_center for i in t.views])
 radius=float((centers-centers.mean(0)).norm(dim=1).max())*1.1
 r.cam.clear()
 rng=np.random.default_rng(24);order=sum([rng.permutation(train).tolist()for _ in range((steps+len(train)-1)//len(train))],[])[:steps]
 assert set(order)==set(train)
 cpu={}
 for v in train+held:
  with Image.open(r.c['workspace']/'images_undistorted'/r.v[v][0])as im:cpu[v]=torch.from_numpy(np.array(im.convert('RGB'),dtype='u1')).permute(2,0,1).contiguous()
 def view(v,grids):
  assert not r.cam
  img=cpu[v].cuda().float().div_(255.)
  c=r.camera(v)
  g=grids.get(v)
  c._semantic_cuda_cache=(torch.zeros((32,*img.shape[1:]),device='cuda') if g is None else F.interpolate(g.cuda()[None],size=img.shape[1:],mode='bilinear',align_corners=False)[0].contiguous())
  try:out=r.render(c,m,r.pipe,r.bg)
  finally:
   c._semantic_cuda_cache=None;r.cam.clear()
  return img,out
 for arm in TRACK:
  dest=folder/(arm+'.csv')
  if dest.exists():continue
  torch.cuda.reset_peak_memory_stats()
  begin=time.monotonic();fit=arm not in ('v5','consensus')
  with torch.no_grad():
   for p,x in zip(params,baseline):p.copy_(x);p.grad=None;p.requires_grad_(fit)
   sh.copy_(fixed_high)
   if arm!='v5':
    params[-1].add_(delta[:,:1]);sh[:,:3].add_(delta[:,1:4])
  m._semantic=rgb_teacher
  grids={}
  if fit and arm!='rgb':
   f,grids=field(sc,arm)
   m._semantic=torch.from_numpy(f).cuda()
  locked=invariant(m)
  if fit:
   rates=[1.6e-6*radius,5.e-4,1.e-4,.00025]
   opt=torch.optim.Adam([dict(params=[p],lr=lr)for p,lr in zip(params,rates)],eps=1.e-10,foreach=False)
   for n,v in enumerate(order):
    for group,lr in zip(opt.param_groups,rates):group['lr']=lr*(.1+.9*np.cos(np.pi*.5*n/steps)**2)
    opt.zero_grad(set_to_none=True)
    img,out=view(v,grids)
    y=out['render'];rgb=.8*((y-img).square()+(8./255)**2).sqrt().mean()+.2*(1-ssim(y,img))
    if v in grids:
     sem=.025*(out['rend_fgt_dist'].mean()+out['rend_fcf_dist'].mean())
     gs=torch.autograd.grad(sem,params[:3],retain_graph=True)
    rgb.backward()
    if v in grids:
     with torch.no_grad():
      for p,g in zip(params,gs):
       gr=p.grad;mag=gr.square().sum(1,keepdim=True)
       z=g-gr*((gr*g).sum(1,keepdim=True).clamp_max(0)/mag.clamp_min(1.e-30))
       gr.add_(z*(mag/z.square().sum(1,keepdim=True).clamp_min(1.e-30)).clamp_max(1.).sqrt())
     del sem,gs,gr,g,z,mag
    opt.step()
    del y,img,out,rgb
   del opt
  torch.cuda.synchronize()
  assert locked==invariant(m) and not m._semantic.requires_grad
  with torch.no_grad():
   if fit:
    # Lossless CPU checkpoint; only geometry and color DC changed.
    loc=TMP/f'multi/{arm}';loc.mkdir(parents=True,exist_ok=True)
    with (loc/f'{sc}.npz').open('wb')as q:np.savez(q,**{k:p.detach().cpu().numpy()for p,k in zip(params,['xyz','scale','quat','dc'])})
   rows=[]
   for v in held:
    img,out=view(v,{})
    y=out['render'].clamp(0,1);alpha=out['rend_alpha'];mask=(alpha>=.5).float().squeeze()
    low,high=mask.chunk(2,dim=0)
    rows.append(dict(scene=sc,method=arm,view=v,click=int(v in plan[sc]['test']),train=len(train),test=len(held),steps=steps if fit else 0,
        psnr=float(-10*torch.log10((y-img).square().mean())),ssim=float(ssim(y,img)),mae=float((y-img).abs().mean()),coverage=float(mask.mean()),
        upper=float(low.mean()),lower=float(high.mean()),edge_f1=edge_f1(y,img),alpha_sha=fp(alpha),feature_sha=locked['_semantic'],
        seed_order=digest(np.array(order,dtype='<i4')),peak_mb=round(torch.cuda.max_memory_allocated()/2**20,1),
        reserved_mb=round(torch.cuda.max_memory_reserved()/2**20,1),free_mb=round(torch.cuda.mem_get_info()[0]/2**20,1)))
    if v in plan[sc]['test']:capture(y,folder/f'{arm}_{v}.png')
    del out,img,y,mask,alpha,low,high
  write(dest,rows)
  print(sc,arm,'held',len(rows),'dB',round(np.mean([x['psnr']for x in rows]),5),'seconds',round(time.monotonic()-begin,2),'peak',rows[-1]['peak_mb'],flush=True)
  del grids
  torch.cuda.empty_cache()
if __name__=='__main__':
 torch.set_num_threads(1)
 S,driver=device()
 for sc in sys.argv[1:]:
  with tempfile.TemporaryDirectory(dir=TMP)as td:one(sc,Path(td),S)
  gc.collect();torch.cuda.empty_cache()
