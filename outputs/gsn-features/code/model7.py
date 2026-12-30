"""Project adapters operate on RGB uint8 HWC and return the valid native feature grid."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
from pathlib import Path
import os,sys,json,hashlib,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(os.getenv('GH_PROJECT',Path(_sp_project)))
TMP=Path(os.getenv('GSN7_TMP','/dev/shm/gsn7'))
class SAM1:
 def __init__(self,device='cuda'):
  sys.path[:0]=[str(PROJECT),str(PROJECT/'libs')]
  from segment_anything import sam_model_registry, SamFeatureExtractor
  ckpt=PROJECT/'libs/segment_anything/sam_vit_h_4b8939.pth'
  self.checkpoint=str(ckpt)
  model=sam_model_registry['vit_h'](checkpoint=str(ckpt)).to(device).eval().requires_grad_(False)
  # Only change the batch size of independent heads, retaining all spatial keys,
  # learned relative positions, fp32 operations and the original projection.
  from types import MethodType
  from segment_anything.modeling.image_encoder import add_decomposed_rel_pos
  def heads(self,x):
   B,H,W,_=x.shape
   qkv=self.qkv(x).reshape(B,H*W,3,self.num_heads,-1).permute(2,0,3,1,4)
   parts=[]
   for piece in qkv.reshape(3,B*self.num_heads,H*W,-1).split(2,dim=1):
    q,k,v=piece.unbind(0)
    s=(q*self.scale)@k.transpose(-2,-1)
    if self.use_rel_pos:s=add_decomposed_rel_pos(s,q,self.rel_pos_h,self.rel_pos_w,(H,W),(H,W))
    parts.append(s.softmax(-1)@v)
    del s
   return self.proj(torch.cat(parts,0).view(B,self.num_heads,H,W,-1).permute(0,2,3,1,4).reshape(B,H,W,-1))
  for block in model.image_encoder.blocks:
   if block.window_size==0:block.attn.forward=MethodType(heads,block.attn)
  self.engine=SamFeatureExtractor(model)
  self.engine.upscale.eval().requires_grad_(False)
 @torch.inference_mode()
 def extract(self,rgb):
  e=self.engine;e.set_image(rgb,image_format='RGB')
  h,w=rgb.shape[:2]
  def crop(z):
   H,W=z.shape[-2:]
   return z[0,:,:max(1,int(H*h/max(h,w))),:max(1,int(W*w/max(h,w)))].contiguous()
  return dict(encoder=crop(e.get_features()),native=crop(e.get_upscaled_features()))
def load(name,device='cuda'):
 if name=='sam1':return SAM1(device)
 if name in ('sam2','sam3'):from sam_family import load as factory
 elif name in ('dinov3','radio'):from image_family import load as factory
 else:raise ValueError(name)
 return factory(name,device=device)
