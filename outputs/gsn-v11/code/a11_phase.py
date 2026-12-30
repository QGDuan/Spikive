"""SAM1's two stride-two transposed convolutions equal 16 phase-conditioned MLPs.
Compare the identity numerically and measure the scale mismatch of the dual-level crop.
No classes, masks, geometry, or query points enter this diagnostic.
"""
from a11_pixels import PROJECT,root,workspace,sha,digest,torch,np,plan,F
from pathlib import Path
import os
from table6 import read,write
from segment_anything.modeling import EncoderUpscale
def phase_mlp(net,e):
 # e [N,256]. Each axis has a high bit (first deconvolution) and low bit (second).
 t,ln,a,u,b=net.output_upscaling
 assert t.stride==t.kernel_size==u.stride==u.kernel_size==(2,2)
 assert t.padding==u.padding==t.output_padding==u.output_padding==(0,0)
 y=e.new_empty((len(e),4,4,32))
 for i in range(2):
  for j in range(2):
   h=e@t.weight[:,:,i,j]+t.bias
   c=h-h.mean(1,keepdim=True)
   h=a(ln.weight*c/(c.square().mean(1,keepdim=True)+ln.eps).sqrt()+ln.bias)
   for r in range(2):
    for s in range(2):
     y[:,i*2+r,j*2+s]=b(h@u.weight[:,:,r,s]+u.bias)
 return y
def mismatch(n,m,length):
 # A sample center in n native sites maps to m coarse sites in V10. A shared stride instead uses 4.
 y=torch.arange(n)+.5
 a=(y*m/n-.5).clamp(0,m-1)
 b=(y/4-.5).clamp(0,m-1)
 return float((b-a).abs().max())*4*length/n
@torch.inference_mode()
def run():
 torch.set_num_threads(2)
 cache=Path(os.environ.get('A11_CACHE','/dev/shm/gsn11/root/grids/sam1'))
 original={(r['scene'],int(r['view'])):r for r in read(root/'metrics/a11_pixels.csv')}
 ck=PROJECT/'libs/segment_anything/sam_vit_h_4b8939.pth'
 assert digest(ck)=='a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e'
 state=torch.load(ck,weights_only=True,mmap=True,map_location='cpu')
 net=EncoderUpscale().eval().requires_grad_(False)
 net.load_state_dict({k.removeprefix('mask_decoder.'):v for k,v in state.items()if k.startswith('mask_decoder.output_upscaling.')},strict=True)
 del state
 # Exact equivalence on a small full map, including all 16 phases.
 gen=torch.Generator().manual_seed(0);p=torch.randn((1,256,8,7),generator=gen)
 full=net(p)[0].permute(1,2,0).reshape(8,4,7,4,32).transpose(1,2).reshape(-1,4,4,32)
 probe=phase_mlp(net,p[0].permute(1,2,0).reshape(-1,256))
 err=(full-probe).abs().max().item()
 assert torch.allclose(full,probe,atol=2e-6,rtol=5e-6)
 rows=[]
 for sc,meta in plan.items():
  with np.load(root.parent/f'gsn-v9/models/general9/local/{sc}_sam1.npz')as a:
   W=torch.from_numpy(a['W']);mean=torch.from_numpy(a['mean'])
  for v in meta['train']:
   with np.load(cache/sc/f'{v}.npz')as data:
    r=original[sc,v]
    assert r['native_hash']==sha(data['native'])and r['encoder_hash']==sha(data['encoder'])
    e=torch.from_numpy(data['encoder']).float()
    u=torch.from_numpy(data['native']).float()
    h,w,_=data['rgb']
   hh,ww=e.shape[-2:];H,U=u.shape[-2:]
   assert H//4==hh and U//4==ww
   # 64 spatial patches per train image, not selected by label or scene.
   iy=torch.arange(8)[:,None]*hh//8
   ix=torch.arange(8)[None,:]*ww//8
   j=e[:,iy,ix].reshape(256,64).T
   phase=phase_mlp(net,j)
   ref=u[:,:4*hh,:4*ww].permute(1,2,0).reshape(hh,4,ww,4,32).transpose(1,2)[iy,ix].reshape(64,4,4,32)
   eq=F.cosine_similarity(phase,ref,dim=-1)
   mean_phase=F.cosine_similarity(phase,phase.mean((1,2),keepdim=True),dim=-1)
   def proj(t,sl):
    return (W[:,sl]@(F.normalize(t,dim=0).flatten(1)-mean[sl,None])).view(32,*t.shape[-2:])
   pe=proj(e,slice(32,None));pu=proj(u,slice(32))
   old=F.interpolate(pe[None],size=(H,U),mode='bilinear',align_corners=False)[0]
   # Keep the last valid token constant beyond its support. Does not invent a missing padded patch.
   fy,fx=torch.meshgrid(torch.arange(H),torch.arange(U),indexing='ij')
   grid=torch.stack([(fx+.5)/(2*ww)-1,(fy+.5)/(2*hh)-1],dim=-1)
   new=F.grid_sample(pe[None],grid[None],mode='bilinear',padding_mode='border',align_corners=False)[0]
   cos=F.cosine_similarity(old+pu,new+pu,dim=0)
   edge=max(mismatch(H,hh,h),mismatch(U,ww,w))
   rows.append(dict(scene=sc,view=v,site_count=64*16,equivalence_max=err,cached_cosine=eq.mean().item(),cached_worst=eq.min().item(),
     phase_mean_cos=mean_phase.mean().item(),residual_h=H-4*hh,residual_w=U-4*ww,max_coord_difference_px=edge,
     fusion_mean_cos=cos.mean().item(),fusion_p01_cos=cos.quantile(.01).item()))
  print(sc,len(rows),flush=True)
 write(root/'metrics/a11_phase.csv',rows)
if __name__=='__main__':run()
