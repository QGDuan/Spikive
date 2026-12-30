"""Multiscale part evidence, separated from whole-object nouns. Same readout in all eight scenes."""
from sem9_dense import *
# BLE/whole objects can co-occur with parts. Evaluate the latter independently.
PARTS={
 9:['windows','a window','window panes'],
 155:['a license plate','a number plate'],
 156:['headlights','a headlight','the lights of a vehicle'],
 157:['a handle','a tool handle','a grip'],
 158:['a tree trunk','tree trunks'],
 159:['a windshield','the windscreen of a vehicle'],
 40:['a cushion','a pillow'],
 154:['a bowl','a metal bowl'],
 153:['a speaker','a loudspeaker'],
 44:['a plaque','a sign'],
 120:['a ball','a sphere'],
 126:['a flowerpot','a plant pot'],
 42:['a small box','a box']}
@torch.inference_mode()
def main():
 torch.cuda.set_per_process_memory_fraction(3600*2**20/torch.cuda.get_device_properties(0).total_memory)
 assert digest(HOME/'clip/model.safetensors')==repos['clip'][2]
 model=CLIPSegForImageSegmentation.from_pretrained(HOME/'clip',use_safetensors=True,local_files_only=True).eval().requires_grad_(False).cuda()
 tokenizer=CLIPTokenizerFast.from_pretrained(HOME/'clip',local_files_only=True)
 cond=model.clip.get_text_features(**tokenizer(sum(PARTS.values(),[]),padding=True,return_tensors='pt').to('cuda'))
 labels=np.array(list(PARTS.keys()),'u1')
 counts=list(map(len,PARTS.values()))
 def predict(pic,shape):
  crop=tensor(pic,(352,352),[.485,.456,.406],[.229,.224,.225])
  hs=model.clip.vision_model(pixel_values=crop,output_hidden_states=True,return_dict=True).hidden_states
  mid=[hs[i+1].expand(len(cond),-1,-1)for i in model.extract_layers]
  raw=model.decoder(mid,cond,return_dict=True).logits
  act=torch.stack([z.mean(0)for z in raw.sigmoid().split(counts,dim=0)])
  return F.interpolate(act[None],size=shape,mode='bilinear',align_corners=False)[0]
 def finer(pic,h,w,n):
  maps=torch.zeros(len(PARTS),h,w,device='cuda')
  count=torch.zeros_like(maps[0])
  H,W=round(2*h/(n+1)),round(2*w/(n+1))
  wx=torch.hann_window(W+2,periodic=False,device='cuda')[1:-1]
  wy=torch.hann_window(H+2,periodic=False,device='cuda')[1:-1]
  weight=wy[:,None]*wx[None,:]
  for y in np.linspace(0,h-H,n).round().astype(int):
   for x in np.linspace(0,w-W,n).round().astype(int):
    r,b=x+W,y+H
    patch=pic.crop(tuple(round(j*sz/den)for j,sz,den in zip((x,y,r,b),pic.size*2,(w,h,w,h))))
    maps[:,y:b,x:r]+=predict(patch,(H,W))*weight
    count[y:b,x:r]+=weight
  assert count.min()>0
  return maps/count
 for sc in ('truck','scan24','scan97','garden','horse','bonsai','room','lounge'):
  path=HOME/'detail'/sc;path.mkdir(parents=True,exist_ok=True)
  for v in plan[sc]['train']:
   dst=path/f'{v}.npz'
   if dst.exists():continue
   with np.load(store/sc/f'{v}.npz')as z:sh=z['label'].shape[1:];sha=z['src'].item()
   with Image.open(workspace(sc)/'images_undistorted'/plan[sc]['files'][str(v)])as im:pic=im.convert('RGB')
   assert hashlib.sha256(np.asarray(pic)).hexdigest()==sha
   # Keep the two strongest scales to require support beyond a single crop.
   full=predict(pic,sh)
   all_scales=torch.stack([full,finer(pic,*sh,2),finer(pic,*sh,3)])
   vote=all_scales.topk(2,dim=0).values.mean(0)
   np.savez(dst,score=vote.half().cpu().numpy(),classes=labels)
  print(sc,torch.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':main()
