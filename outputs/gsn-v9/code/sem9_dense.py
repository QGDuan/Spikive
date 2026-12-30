"""Frozen semantic readouts on the 15 training views only. No click or test masks here."""
from sem9_labels import *
from input5_geometry import workspace
import torch,numpy as np,time,csv,hashlib
import torch.nn.functional as F
from PIL import Image
from transformers import Mask2FormerForUniversalSegmentation,CLIPSegForImageSegmentation,CLIPTokenizerFast
from sem9_fetch import digest,repos
from grid7 import plan
from table6 import write as table
store=HOME/'posteriors'
def tensor(im,hw,mean,std):
 x=torch.from_numpy(np.array(im.resize((hw[1],hw[0]),Image.Resampling.BILINEAR))).cuda().float().permute(2,0,1)[None]/255
 return (x-x.new_tensor(mean)[None,:,None,None])/x.new_tensor(std)[None,:,None,None]
@torch.inference_mode()
def main():
 write()
 torch.cuda.set_per_process_memory_fraction(5100*2**20/torch.cuda.get_device_properties(0).total_memory)
 for k in repos:assert digest(HOME/k/'model.safetensors')==repos[k][2]
 print('verified',flush=True)
 model=Mask2FormerForUniversalSegmentation.from_pretrained(HOME/'ade',use_safetensors=True,local_files_only=True).eval().requires_grad_(False).cuda()
 text=CLIPSegForImageSegmentation.from_pretrained(HOME/'clip',use_safetensors=True,local_files_only=True).eval().requires_grad_(False).cuda()
 tokens=CLIPTokenizerFast.from_pretrained(HOME/'clip',local_files_only=True)(TEXT,padding=True,return_tensors='pt')
 cond=text.clip.get_text_features(**tokens.to('cuda'))
 print('readouts ready',cond.shape,flush=True)
 stats=[]
 for sc in ('scan97','garden','horse','scan24','truck','bonsai','room','lounge'):
  scenes=plan[sc]
  path=store/sc;path.mkdir(parents=True,exist_ok=True)
  assert set(scenes['train']).isdisjoint(scenes['test']) and len(scenes['train'])==15
  for v in scenes['train']:
   dest=path/f'{v}.npz'
   if not dest.is_file():
    start=time.time()
    with Image.open(workspace(sc)/'images_undistorted'/scenes['files'][str(v)])as im:pic=im.convert('RGB')
    w,h=pic.size
    sh=tuple(max(32,round(16*a/max(h,w))*32) for a in [h,w])
    src=tensor(pic,sh,[.485,.456,.406],[.229,.224,.225])
    res=model(pixel_values=src)
    classes=res.class_queries_logits[0].softmax(-1)[:,:150]
    probs=res.masks_queries_logits[0].sigmoid()
    ade=torch.einsum('qk,qhw->khw',classes,probs)
    # CLIPSeg maps a *single* vision sequence to all prompts via its learned decoder.
    crop=tensor(pic,(352,352),[.485,.456,.406],[.229,.224,.225])
    hs=text.clip.vision_model(pixel_values=crop,output_hidden_states=True,return_dict=True).hidden_states
    mid=[hs[i+1].expand(len(TEXT),-1,-1)for i in text.extract_layers]
    raw=text.decoder(mid,cond,return_dict=True).logits
    if not stats:
     direct=text(pixel_values=crop,input_ids=tokens.input_ids[:1],attention_mask=tokens.attention_mask[:1]).logits[0]
     diff=(direct-raw[0]).abs().max().item();print('decoder drift',diff,flush=True)
     assert diff<.001
    target=tuple(2*i//3 for i in sh)
    dense=F.interpolate(ade[None],size=target,mode='bilinear',align_corners=False)[0]
    dense=dense/dense.sum(0).clamp_min(1e-7)
    ex=F.interpolate(raw.sigmoid()[None],size=target,mode='bilinear',align_corners=False)[0]
    # Treat the strongest extra category as a Bernoulli decision against the ADE vocabulary.
    pr,idx=ex.max(0)
    full=torch.cat((dense*(1-pr),torch.zeros_like(ex).scatter_(0,idx[None],pr[None])))
    top,k=full.topk(4,dim=0)
    assert torch.isfinite(top).all()
    passed=np.asarray([h,w])
    with dest.with_suffix('.part').open('wb')as f:
     np.savez(f,label=(k+1).byte().cpu().numpy(),score=top.half().cpu().numpy(),shape=passed,src=hashlib.sha256(np.array(pic)).hexdigest(),sec=time.time()-start)
    dest.with_suffix('.part').replace(dest)
    del raw,hs,mid,src,res,probs,ade,dense,ex,pr,full,idx
   with np.load(dest)as t:
    stats.append(dict(scene=sc,view=v,sha=t['src'].item(),seconds=float(t['sec']),height=t['label'].shape[1],width=t['label'].shape[2],max_mib=round(torch.cuda.max_memory_allocated()/2**20,2)))
  table(ROOT/'metrics/semantic_train9.csv',stats)
  (path/'DONE').write_text('15')
  print(sc,len(stats),stats[-1],flush=True)
 assert len(stats)==120
if __name__=='__main__':main()
