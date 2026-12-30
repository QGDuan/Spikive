"""CPU replay. Read training RGB only. Refuse to touch any held view."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
from pathlib import Path
import sys,json,os,time,hashlib
import numpy as np
import cv2
import torch as t
import torch.nn.functional as fn
from PIL import Image
os.environ["CUDA_VISIBLE_DEVICES"]=""
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]
G=Path(_sp_project)
EX=OUT/'gsn-v29/extended/raw'
R=Path((_sp_data + '/gsn-v26/sam2'))
sys.path[:0]=[str(EX/'code'),str(G/'core/gsn_features'),str(G)]
import frozen
from sam_family import SAM2
def sha(a):
 return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def load(s):
 if s.startswith('d_'):
  x=next(frozen.images(s))
  rgb,m=x
  p=EX/'tokens/sam2'/f"{s}_{m['view']}.npy"
  assert sha(rgb)==m['rgb_sha256']
  return rgb,m['view'],p
 a=json.loads((OUT/'gsn-features/plan.json').read_text())[s]
 v=a['train'][0];assert v not in a['test']
 p=OUT/'gsn-v26/raw/tokens/sam2'/f'{s}_{v}.npy'
 m=json.loads(p.with_suffix('.json').read_text())
 rgb=np.array(Image.open(m['source']).convert('RGB'));assert sha(rgb)==m['source_rgb_sha256']
 return rgb,v,p
def proj(native,emb,basis,h,w):
 W=t.from_numpy(basis['W']);mu=t.from_numpy(basis['mu'])
 def branch(v,M):
  z=t.einsum('dc,chw->dhw',M,fn.normalize(v,dim=0))
  return fn.interpolate(z[None],size=(h,w),mode='bilinear',align_corners=False)[0]
 a=branch(native,W[:,:32])-(W[:,:32]@mu[:32])[:,None,None]
 b=branch(emb,W[:,32:])-(W[:,32:]@mu[32:])[:,None,None]
 return a,b
def summary(v):
 data=v.detach().cpu().numpy()
 return dict(mean=float(data.mean()),quantile_05_50_95=np.quantile(data,[.05,.5,.95]).tolist())
def run(s,model):
 st=time.time()
 rgb,v,p=load(s)
 saved=t.from_numpy(np.load(p)).permute(2,0,1)
 seen={}
 def hook(m,inputs,output):
  seen['vision_features']=output['vision_features'][0].clone().contiguous()
 handle=model.model.image_encoder.register_forward_hook(hook)
 grids=model.extract(rgb);handle.remove()
 raw=seen['vision_features']
 enc=grids['encoder'];native=grids['native']
 no_mem=model.model.no_mem_embed.flatten()[:,None,None]
 ret=dict(view=v,rgb_sha=sha(rgb),rgb_hw=list(rgb.shape[:2]),source=str(p),raw_shape=list(raw.shape),native_shape=list(native.shape),raw_vs_v29_cos=summary(fn.cosine_similarity(raw,saved,dim=0)),raw_vs_v29_l1=float((raw-saved).abs().mean()),raw_vs_predictor_cos=summary(fn.cosine_similarity(raw,enc,dim=0)),max_error_encoder_minus_raw_plus_no_mem=float((enc-(raw+no_mem)).abs().max()))
 if s.startswith('d_'):
  b=np.load(R/s[2:]/'basis.npz')
  h,w=rgb.shape[:2];a,c=proj(native,enc,b,h,w)
  _,rc=proj(native,raw,b,h,w)
  ret.update(dual_vs_encoder_only=summary(fn.cosine_similarity(a+c,c,dim=0)),dual_vs_native_only=summary(fn.cosine_similarity(a+c,a,dim=0)),dual_vs_raw_in_encoder_branch=summary(fn.cosine_similarity(a+c,a+rc,dim=0)),dual_vs_raw_only=summary(fn.cosine_similarity(a+c,rc,dim=0)))
 ret.update(sec=time.time()-st)
 return ret
if __name__=='__main__':
 t.set_num_threads(4);cv2.setNumThreads(1)
 model=SAM2('cpu')
 report={}
 with t.inference_mode():
  for scene in sys.argv[1:] or ['d_Barn','d_dtu_24','d_bicycle','horse','scan24','d_room']:
   report[scene]=run(scene,model)
   print(scene,report[scene],flush=True)
   (HERE/'cpu_replay.json').write_text(json.dumps(report,indent=2)+'\n')
