"""Single universal part vocabulary and one fixed two-scale CLIPSeg readout."""
from sem9_dense import *
# Existing ADE IDs are reused for synonyms. All calls share one list.
APPEND={9:'the windows',15:'a door',136:'a vase',133:'a sculpture',40:'a cushion',126:'a plant pot',31:'an armchair',68:'a book',29:'a rug',16:'a table',67:'flowers',44:'a sign',42:'a box',20:'a chair',84:'a truck',120:'a ball'}
words=TEXT+list(APPEND.values())
labels=list(range(151,151+len(TEXT)))+list(APPEND)
@torch.inference_mode()
def run():
 torch.cuda.set_per_process_memory_fraction(3700*2**20/torch.cuda.get_device_properties(0).total_memory)
 assert digest(HOME/'clip/model.safetensors')==repos['clip'][2]
 model=CLIPSegForImageSegmentation.from_pretrained(HOME/'clip',use_safetensors=True,local_files_only=True).eval().requires_grad_(False).cuda()
 tokens=CLIPTokenizerFast.from_pretrained(HOME/'clip',local_files_only=True)(words,padding=True,return_tensors='pt')
 cond=model.clip.get_text_features(**tokens.to('cuda'))
 def predict(pic,shape):
  crop=tensor(pic,(352,352),[.485,.456,.406],[.229,.224,.225])
  hs=model.clip.vision_model(pixel_values=crop,output_hidden_states=True,return_dict=True).hidden_states
  mid=[hs[i+1].expand(len(words),-1,-1)for i in model.extract_layers]
  raw=model.decoder(mid,cond,return_dict=True).logits
  return F.interpolate(raw.sigmoid()[None],size=shape,mode='bilinear',align_corners=False)[0]
 for sc in ('scan97','scan24','garden','truck','horse','bonsai','room','lounge'):
  path=HOME/'parts'/sc;path.mkdir(parents=True,exist_ok=True)
  for v in plan[sc]['train']:
   dst=path/f'{v}.npz'
   if dst.exists():continue
   with np.load(store/sc/f'{v}.npz')as z:sh=z['label'].shape[1:];sha=z['src'].item()
   with Image.open(workspace(sc)/'images_undistorted'/plan[sc]['files'][str(v)])as im:pic=im.convert('RGB')
   assert hashlib.sha256(np.asarray(pic)).hexdigest()==sha
   full=predict(pic,sh)
   fine=torch.zeros_like(full)
   coverage=torch.zeros_like(full[0])
   h,w=sh
   for y in (0,h//3):
    for x in (0,w//3):
     r,b=x+w-w//3,y+h-h//3
     patch=pic.crop(tuple(round(j*sz/den)for j,sz,den in zip((x,y,r,b),pic.size*2,(w,h,w,h))))
     pp=predict(patch,(b-y,r-x))
     fine[:,y:b,x:r]+=pp
     coverage[y:b,x:r]+=1
   both=(full+fine/coverage[None])/2
   result=[]
   for probs in (full,both):
    p,i=probs.max(0)
    result.extend([np.array(labels,dtype=np.uint8)[i.cpu().numpy()],p.half().cpu().numpy()])
   np.savez(dst,**dict(zip(('c0','p0','c1','p1'),result)))
  (path/'DONE').write_text('15')
  print(sc,torch.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':run()
