"""Smoke-test the actual checkout's RGB service, CHW export and all four selectors."""
import os,sys,json,tempfile,numpy as np,torch
from pathlib import Path
from PIL import Image
from model7 import PROJECT,TMP,ROOT
sys.path[:0]=[str(PROJECT),str(PROJECT/'libs')]
from core.feature import FeatureExtractor
from core.feature_service import FeatureService
from table6 import write
os.environ.setdefault('GSN7_SAM_HOME',str(Path.home()/'.cache/GaussianNeurons/sam'))
os.environ.setdefault('GSN7_IMAGE_ROOT',str(Path.home()/'.cache/GaussianNeurons/image_family'))
torch.set_num_threads(4)
class Case:
 semantic_dim=32
 def __init__(self,root,name):
  self.workspace=root
  self.data={'features.module':name,name+'.device':'cpu','output.save_visualization':False}
 def get(self,k,v=None):return self.data.get(k,v)
def run():
 rgb=np.array(Image.open(ROOT.parents[1]/'work/interactive/scenes/truck/scene/images_undistorted/0061.png').convert('RGB').resize((320,192)))
 rows=[]
 with tempfile.TemporaryDirectory(dir=TMP)as td:
  root=Path(td);source=root/'input';source.mkdir()
  f=source/'frame.png';Image.fromarray(rgb).save(f)
  for key in ('sam3','dinov3','radio','sam2'):
   cfg=Case(root,key);service=FeatureService(cfg)
   if key=='sam3':
    try:service.ensure_loaded()
    except FileNotFoundError as e:assert 'GSN7_SAM3_CHECKPOINT'in str(e)
    else:raise RuntimeError('Expected SAM3 to require a local checkpoint')
    print('sam3 guard: OK',flush=True);continue
   feat=service.extract_for_image(rgb)
   assert feat.shape==(32,*rgb.shape[:2]) and not feat.requires_grad
   engine=service._extractor;raw=engine.extractor.extract(rgb)[0]
   assert torch.equal(raw,engine._crop_feature(raw,rgb.shape[:2]))
   assert torch.equal(feat,engine._upsample_to_size(raw,rgb.shape[:2]))
   out=root/key;out.mkdir()
   engine._process(f,out)
   saved=torch.load(out/'frame.pt',map_location='cpu',weights_only=True)
   diff=float((feat.cpu()-saved).abs().max())
   assert diff<1e-5 and not saved.requires_grad
   r=dict(backend=key,C=raw.size(0),H=raw.size(1),W=raw.size(2),h=saved.size(1),w=saved.size(2),error=diff,finite=bool(torch.isfinite(saved).all()))
   rows.append(r);print(r,flush=True);engine.unload()
 write(ROOT/'metrics/checkout7.csv',rows)
if __name__=='__main__':run()
