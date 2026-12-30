"""Isolated extension of V14 own12.py. This file is explicitly mask-supervised.
Derive single/multi prompt responses from identical logits and calibrated training RGB.
"""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
from reconstruct import *
import importlib.util as iu
os.environ['GSN7_SAM_HOME']=str(Path.home()/'.cache/GaussianNeurons/sam')
os.environ['GSN7_SAM2_SIZE']='large'
p=(Path(_sp_project) / 'core/gsn_features/sam_family.py')
spec=iu.spec_from_file_location('original_sam_family',p);sam=iu.module_from_spec(spec);spec.loader.exec_module(sam)
def view_files(s,v):return [U/k/'sam2'/s/f'{v}.npz'for k in ('stim','stim3')]
@torch.inference_mode()
def run():
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.37)
    model=sam.SAM2('cuda');m=model.model;e=model.predictor;pe=m.sam_prompt_encoder
    assert not m.training and not any(p.requires_grad for p in m.parameters())
    assert sha(Path(model.checkpoint).read_bytes())=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
    ledger={};begin=time.monotonic()
    for s,cfg in read(Z/'extended/metrics/maps.json').items():
        sc=s[2:];plan,cams=read_plan(sc);train=plan['train']
        assert train==cfg['train'] and set(train).isdisjoint(plan['held'])
        paths={v:view_files(s,v)for v in train}
        inputs=calibrated(sc,cams,plan,[v for v in train if not all(p.is_file() for p in paths[v])])
        for v in train:
            if v in inputs:
                rgb=inputs[v][0];h,w=rgb.shape[:2]
                assert sha(rgb)==read(Z/f'extended/raw/tokens/sam2/{s}_{v}.json')['rgb_sha256']
                H,W=[int(x*1024/max(h,w)+.5)for x in(h,w)]
                grid=np.stack(np.meshgrid(np.arange(16,W,32),np.arange(16,H,32)),axis=-1).reshape(-1,2).astype('f4')
                e.set_image(rgb);z=e.get_image_embedding()
                x=torch.tensor(grid,device='cuda')*torch.tensor([1024/W,1024/H],device='cuda')
                ys=[];ss=[]
                for q in x.split(32):
                    se,de=pe(points=(q[:,None],torch.ones((len(q),1),device='cuda',dtype=torch.int)),boxes=None,masks=None)
                    logits,b,_,_=m.sam_mask_decoder(image_embeddings=z,image_pe=pe.get_dense_pe(),
                        sparse_prompt_embeddings=se,dense_prompt_embeddings=de,multimask_output=True,
                        repeat_image=len(q)>1,high_res_features=e._features['high_res_feats'])
                    logits=F.interpolate(logits,size=(round(H/4),round(W/4)),mode='bilinear',align_corners=False)
                    assert b.shape==(len(q),3)
                    ys.append(logits>0);ss.append(b)
                a=torch.cat(ys);b=torch.cat(ss);e.reset_predictor()
                assert b.isfinite().all()
                for multi,out in enumerate(paths[v]):
                    arr=a.flatten(0,1) if multi else a[torch.arange(len(a),device='cuda'),b.argmax(1)]
                    qual=b.flatten() if multi else b.max(1).values
                    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.part')
                    with tmp.open('wb')as f:
                        np.savez(f,xy=(grid.repeat(3,0)if multi else grid)/4,shape=[h,w],signal=np.packbits(arr.cpu().numpy(),axis=-1),
                          quality=qual.float().cpu().numpy(),w=arr.shape[2],encoder=sha(z.cpu().numpy()),rgb=sha(rgb))
                    tmp.replace(out)
            for dest in paths[v]:ledger[str(dest.relative_to(U))]=sha(dest.read_bytes())
            print(s,v,len(ledger)//2,round(time.monotonic()-begin,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    assert len(ledger)==592
    write(U/'metrics/w14_input.json',ledger)
if __name__=='__main__':run()
