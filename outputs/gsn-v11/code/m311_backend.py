"""SAM3.0 official image backbone + interactive pyramid, with only the FHGS readout layers.
No image mask generation, network downloads, or fallback teachers. CPU meta shapes can be checked without weights.
"""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
import os,sys,hashlib,json
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import numpy as np
from PIL import Image

HOME=Path(os.getenv('GSN7_SAM_HOME',str(Path.home()/'.cache/GaussianNeurons/sam')))
SOURCE=Path(os.getenv('GSN7_SAM3_SOURCE',str(HOME/'official3'))).expanduser()
PROJECT=Path(os.getenv('GH_PROJECT',str(Path(_sp_project))))
REVISION='8a0d491a3db545df8ef4a72893a01dbb5de8a33d'
def filehash(path):
 h=hashlib.sha256()
 with path.open('rb')as f:
  for x in iter(lambda:f.read(4*1024**2),b''):h.update(x)
 return h.hexdigest()
def authorized_path(path=None):
 p=Path(path or os.getenv('GSN7_SAM3_CHECKPOINT')or HOME/'sam3.pt').expanduser()
 if not p.is_file():
  raise FileNotFoundError('SAM3 weight missing. Set GSN7_SAM3_CHECKPOINT to your authorized local Meta sam3.pt. No model was loaded or downloaded.')
 return p.resolve()
def official():
 if not (SOURCE/'sam3/model_builder.py').is_file():
  raise FileNotFoundError(f'Official SAM3 source not found in {SOURCE}. Run bash code/m311_bootstrap.sh first.')
 sys.path[:0]=[str(SOURCE),str(HOME/'pkgs'),str(PROJECT),str(PROJECT/'libs')]
 import sam3.model_builder as build
 if Path(build.__file__).resolve()!=(SOURCE/'sam3/model_builder.py').resolve():
  raise RuntimeError('Unexpected SAM3 installation on sys.path')
 if (SOURCE/'REVISION').exists()and (SOURCE/'REVISION').read_text().strip()!=REVISION:
  raise RuntimeError('Unexpected SAM3 version. Verify the model implementation.')
 from sam3.sam.mask_decoder import MaskDecoder
 from sam3.model.sam3_image_processor import Sam3Processor
 from core.gsn_features.sam_family import _grids
 return build,MaskDecoder,Sam3Processor,_grids

class Vision(nn.Module):
 def __init__(self):
  super().__init__()
  build,decoder,processor,self._readout=official()
  # The default full builder precomputes unused positional maps on CUDA even in CPU mode.
  # We never instantiate text, tracker history, prompts, or a mask-generating transformer.
  linspace=torch.linspace
  with torch.device('meta'),patch.object(torch,'linspace',lambda *a,**kw:linspace(*a,**dict(kw,device='cpu'))):
   self.trunk=build._create_vit_backbone()
   dual=build._create_vit_neck(build._create_position_encoding(),self.trunk,True)
   self.neck=dual.sam2_convs[:3]
   dec=decoder(transformer_dim=256,transformer=nn.Identity(),use_high_res_features=True)
   self.readout=nn.Module()
   for name in ('output_upscaling','conv_s0','conv_s1'):
    setattr(self.readout,name,getattr(dec,name))
   self.no_mem_embed=nn.Parameter(torch.empty(1,1,256))
  self.transform=processor(None,device='cpu').transform
  self.eval().requires_grad_(False)
  self.checkpoint_sha=None
 @staticmethod
 def external(k):
  if k=='no_mem_embed':return 'tracker.'+k
  if k.startswith('readout.'):return 'tracker.sam_mask_decoder.'+k[8:]
  if k.startswith('trunk.'):return 'detector.backbone.vision_backbone.'+k
  if k.startswith('neck.'):return 'detector.backbone.vision_backbone.sam2_convs.'+k[5:]
  raise KeyError(k)
 def load_frozen(self,path,device,expected=None):
  p=authorized_path(path)
  digest=filehash(p)
  if expected and digest!=expected:raise ValueError('SAM3 checkpoint SHA-256 mismatch')
  obj=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
  if not isinstance(obj,dict):raise ValueError('Expected an original Meta SAM3 checkpoint')
  weights=obj.get('model',obj)
  expected_map=self.state_dict()
  missing=[self.external(k)for k in expected_map if self.external(k)not in weights]
  if missing:raise ValueError(f'Missing {len(missing)} required SAM3 fields. First missing key {missing[0]}')
  chosen={}
  for k,v in expected_map.items():
   x=weights[self.external(k)]
   if not isinstance(x,torch.Tensor)or x.shape!=v.shape or x.is_complex()!=v.is_complex()or x.is_floating_point()!=v.is_floating_point():
    raise ValueError(f'Invalid checkpoint tensor {self.external(k)}')
   chosen[k]=x.to(dtype=v.dtype)
  self.load_state_dict(chosen,strict=True,assign=True)
  self.to(device).eval().requires_grad_(False)
  if any(x.is_meta for x in [*self.parameters(),*self.buffers()]):raise RuntimeError('Uninitialized SAM3 tensors')
  self.checkpoint_sha=digest
  return self
 def forward(self,img):
  x=self.trunk(img)[-1]
  d=self.readout
  low=self.neck[2](x)+self.no_mem_embed.view(1,256,1,1)
  mid=d.conv_s1(self.neck[1](x))
  fine=d.conv_s0(self.neck[0](x))
  return self._readout(d,low,(fine,mid))
 @torch.inference_mode()
 def extract(self,rgb):
  if not self.checkpoint_sha:raise RuntimeError('SAM3 weights required for real extraction')
  if not isinstance(rgb,np.ndarray)or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError('Expected RGB uint8 HWC')
  from torchvision.transforms import v2
  x=v2.functional.to_image(Image.fromarray(rgb)).to(self.no_mem_embed.device)
  result=self(self.transform(x)[None])
  for k,shape in [('encoder',(256,72,72)),('native',(32,288,288))]:
   if tuple(result[k].shape)!=shape or not torch.isfinite(result[k]).all():raise ValueError('Invalid SAM3 '+k)
  return result

def shape_check():
 model=Vision()
 with torch.inference_mode():
  fields=model(torch.empty(1,3,1008,1008,device='meta'))
  assert {k:tuple(x.shape)for k,x in fields.items()}=={'native':(32,288,288),'encoder':(256,72,72)}
  assert all(v.is_meta for v in fields.values()) and not model.training and not any(x.requires_grad for x in model.parameters())
  try:model.extract(np.zeros((1,1,3),'u1'))
  except RuntimeError as e:assert 'weights required'in str(e)
  else:raise AssertionError('Uninitialized extraction accepted')
  assert len({model.external(k)for k in model.state_dict()})==len(model.state_dict())
 return dict(test='architecture_only',checkpoint_loaded=False,image_inference=False,revision=REVISION,
             required_tensors=len(model.state_dict()),parameters=sum(x.numel()for x in model.parameters()),
             dimensions={k:list(x.shape)for k,x in fields.items()},reject_uninitialized=True)
if __name__=='__main__':print(json.dumps(shape_check()))
