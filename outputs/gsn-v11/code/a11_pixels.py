"""Replay SAM1 ViT-H using the project's original wrapper logic, without modifying any versioned cache."""
from pathlib import Path
import sys, hashlib, json, csv, time, gc, subprocess
import numpy as np
import torch
import torch.nn.functional as F
from grid7 import plan, PROJECT
from input5_geometry import workspace
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT),str(PROJECT/'libs')]
from segment_anything import sam_model_registry,SamFeatureExtractor
from core.feature import FeatureExtractor,SAMFeatureExtractorWrapper
from utils.image import load_image
sha=lambda a:hashlib.sha256(a if isinstance(a,bytes) else np.ascontiguousarray(a)).hexdigest()
def digest(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def save(rows):
 out=root/'metrics/a11_pixels.csv'
 with out.with_suffix('.tmp').open('w',encoding='utf-8-sig',newline='') as f:
  o=csv.DictWriter(f,list(rows[0]));o.writeheader();o.writerows(rows)
 out.with_suffix('.tmp').replace(out)
def checkcode():
 original=subprocess.check_output(['git','show','HEAD:core/feature.py'],cwd=PROJECT).decode()
 new=(PROJECT/'core/feature.py').read_text()
 def section(s,k,end):return s[s.index(k):s.index(end,s.index(k)+len(k))]
 wrapper='\nclass SAMFeatureExtractorWrapper(BaseFeatureExtractor):'
 assert original[original.index(wrapper):]==new[new.index(wrapper):]
 assert section(original,'    def _process(', '    def _crop_feature(')==section(new,'    def _process(','    def _crop_feature(')
 assert section(original,'    def _upsample_to_size(', '    def _visualize(')==section(new,'    def _upsample_to_size(', '    def _visualize(')
 for name in ('libs/segment_anything/feature_extractor.py','utils/image.py'):
  if subprocess.run(['git','ls-files','--error-unmatch',name],cwd=PROJECT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
   assert subprocess.check_output(['git','show','HEAD:'+name],cwd=PROJECT)==(PROJECT/name).read_bytes()
@torch.inference_mode()
def run():
 checkcode()
 torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory)
 torch.set_num_threads(2)
 ck=PROJECT/'libs/segment_anything/sam_vit_h_4b8939.pth';dc=digest(ck)
 print('checkpoint',dc,flush=True)
 # Allocate on GPU + memory-map checkpoint to avoid a second ViT-H CPU copy.
 with torch.device('cuda'):sam=sam_model_registry['vit_h']()
 state=torch.load(ck,mmap=True,map_location='cpu',weights_only=True)
 sam.load_state_dict(state,strict=True)
 del state
 sam.cuda().eval().requires_grad_(False)
 wrapper=SAMFeatureExtractorWrapper({'model_type':'vit_h','upscale':True,'device':'cuda'})
 assert not getattr(wrapper,'valid_grid',False)
 wrapper._extractor=SamFeatureExtractor(sam)
 wrapper._extractor.upscale.eval().requires_grad_(False)
 pipe=FeatureExtractor(wrapper,{})
 src={(row['scene'],int(row['view']),row['layer']):row for row in csv.DictReader((root.parent/'gsn-v10/metrics/r10_extract_sam1.csv').open(encoding='utf-8-sig'))}
 rows=[]
 for sc,meta in plan.items():
  d=workspace(sc)
  assert len(meta['train'])==15 and not set(meta['train'])&set(meta['test'])
  for v in meta['train']:
   start=time.monotonic()
   filename=meta['files'][str(v)];p=d/'images_undistorted'/filename
   image=load_image(p)
   hh,ww=image.shape[:2]
   enc,up=wrapper.extract(image)
   field=pipe._crop_feature(up,(hh,ww)).contiguous()
   neck=pipe._crop_feature(enc,(hh,ww)).contiguous()
   output=pipe._upsample_to_size(field,(hh,ww))
   row=dict(scene=sc,view=v,image=filename,source=sha(image),checkpoint=dc,full_h=hh,full_w=ww)
   for k,a in [('native',field),('encoder',neck)]:
    ref=src[sc,v,k]
    row[k+'_hash']=sha(a.cpu().numpy().astype('<f2'))
    row[k+'_size']='x'.join(map(str,a.shape))
    row[k+'_equal']=int(row[k+'_hash']==ref['checksum']==ref['v7'])
    assert tuple(a.shape)==tuple(map(int,(ref['C'],ref['H'],ref['W'])))
   row['rgb_equal']=int(row['source']==ref['source'])
   row['v10_chunked']=int(float(ref['peak_mib'])<=4096.)
   output_hash=sha(output.cpu().numpy());row['output']=output_hash
   q=d/'semantics'/(p.stem+'.pt')
   compact=q.with_suffix('.sam11.npz')
   row['legacy']=int(q.is_file() or compact.is_file())
   if row['legacy']:
    if q.is_file():
     target=torch.load(q,map_location='cpu',weights_only=True)
    else:
     from cache11_bilinear import decode
     import io
     target=torch.load(io.BytesIO(decode(compact)),map_location='cpu',weights_only=True)
    raw=sha(target.numpy())
    assert target.shape==output.shape
    row.update(old_map=raw,map_equal=int(raw==output_hash))
    old=target.cuda()
    delta=(output-old).abs()
    row.update(max_error=delta.max().item(),mae=delta.mean().item(),cosine=F.cosine_similarity(output,old,dim=0).mean().item())
    del target,old,delta
   row.update(s=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()/2**20)
   print(sc,v,row['native_equal'],row['encoder_equal'],row.get('map_equal'),row.get('max_error'),round(row['peak']),flush=True)
   rows.append(row)
   del image,field,neck,output
   if len(rows)%5==0:save(rows)
 save(rows)
if __name__=='__main__':run()
