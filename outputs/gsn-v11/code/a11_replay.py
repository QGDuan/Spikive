"""Recreate V10 SAM1 train-only grids, checking against archived head and input SHA."""
import os, sys, csv, time
from pathlib import Path
from types import MethodType
from a11_pixels import PROJECT,root,workspace,sam_model_registry,SamFeatureExtractor,sha,digest,torch,np,plan,load_image
from core.gsn_features.refined import _global_heads
cache=Path(os.environ.get('A11_CACHE','/dev/shm/gsn11/root/grids/sam1'))
@torch.inference_mode()
def run():
 torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory)
 torch.set_num_threads(2)
 ck=PROJECT/'libs/segment_anything/sam_vit_h_4b8939.pth'
 assert digest(ck)=='a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e'
 with torch.device('cuda'): sam=sam_model_registry['vit_h']()
 state=torch.load(ck,mmap=True,map_location='cpu',weights_only=True)
 sam.load_state_dict(state,strict=True)
 del state
 sam.cuda().eval().requires_grad_(False)
 engine=SamFeatureExtractor(sam)
 engine.upscale.eval().requires_grad_(False)
 old={(row['scene'],int(row['view']),row['layer']):row for row in csv.DictReader((root.parent/'gsn-v10/metrics/r10_extract_sam1.csv').open(encoding='utf-8-sig'))}
 scenes=list(sys.argv[1:]) or ['scan97']+[s for s in plan if s!='scan97']
 full=Path(os.environ['A11_FULL']) if os.environ.get('A11_FULL') else None
 checks=[]
 for sc in scenes:
  d=workspace(sc);meta=plan[sc]
  base=cache/sc;base.mkdir(exist_ok=True,parents=True)
  for v in meta['train']:
   dst=base/f'{v}.npz'
   src=old[sc,v,'native']['source']
   def verify(data):
    assert data['sha'].item()==src
    for layer in ['native','encoder']:
     a=data[layer];ref=old[sc,v,layer]
     assert a.dtype==np.float16 and tuple(a.shape)==tuple(int(ref[k])for k in ('C','H','W'))
     assert sha(a)==ref['checksum']==ref['v7'],(sc,v,layer,sha(a),ref['checksum'])
   orig=full/sc/f'{v}.npy' if full else None
   if not dst.is_file() or (orig is not None and not orig.is_file()):
    start=time.monotonic()
    rgb=load_image(d/'images_undistorted'/meta['files'][str(v)])
    assert sha(rgb)==src
    hh,ww=rgb.shape[:2]
    chunk=float(old[sc,v,'native']['peak_mib'])<=4096.
    for block in sam.image_encoder.blocks:
     if block.window_size==0:
      if chunk:block.attn.forward=MethodType(_global_heads,block.attn)
      elif 'forward' in vars(block.attn):del block.attn.forward
    engine.set_image(rgb,image_format='RGB')
    def crop(a):
     H,W=a.shape[-2:]
     return a[0,:,:max(1,H*hh//max(hh,ww)),:max(1,W*ww//max(hh,ww))].contiguous().cpu().numpy().astype('<f2')
    data={'native':crop(engine.get_upscaled_features()),'encoder':crop(engine.get_features()),'rgb':np.array(rgb.shape),
          'seconds':time.monotonic()-start,'sha':np.asarray(src),'peak':torch.cuda.max_memory_allocated()/2**20}
    verify(data)
    if orig is not None:
     feat=engine.get_features()[0].contiguous().cpu().numpy()
     assert feat.dtype==np.float32 and feat.shape==(256,64,64)
     orig.parent.mkdir(exist_ok=True,parents=True)
     tmp=orig.with_suffix('.part')
     with tmp.open('wb') as f: np.save(f,feat)
     tmp.replace(orig)
    tmp=dst.with_suffix('.part')
    with tmp.open('wb')as f:np.savez(f,**data)
    tmp.replace(dst)
   with np.load(dst)as z:
    verify(z)
    if orig is not None:
     feat=np.load(orig)
     assert feat.dtype==np.float32 and feat.shape==(256,64,64)
     _,h,w=z['encoder'].shape
     assert np.array_equal(feat[:,:h,:w].astype('<f2'),z['encoder'])
     checks.append(dict(scene=sc,view=v,hash=sha(feat),same_crop=1,chunk=int(float(old[sc,v,'native']['peak_mib'])<=4096.)))
   print(sc,v,'ok',flush=True)
  if full:(full/sc/'READY').write_text('15\n')
  (base/'READY').write_text('15\n')
 if full and len(checks)==120:
  with (root/'metrics/a11_full.csv').open('w',newline='',encoding='utf-8-sig') as f:
   w=csv.DictWriter(f,list(checks[0]));w.writeheader();w.writerows(checks)
 print('READY',len(scenes),torch.cuda.max_memory_allocated()/2**20)
if __name__=='__main__':run()
