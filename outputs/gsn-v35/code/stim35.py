"""Extract SAM2.1 Hiera-L's native/encoder maps and its own V12 training responses in one pass."""
from common35 import *
b=activate()
import sam_family as sm,torch
import torch.nn.functional as F
from PIL import Image
import time
def npz(p,**kw):
    t=p.with_suffix('.partial')
    with t.open('wb')as f:np.savez(f,**kw)
    t.replace(p)
@torch.inference_mode()
def fit(s,model):
    dst=K/'stim/sam2'/s
    grids=K/'input/grids/sam2'/s
    raw=K/'rgb'/s/'images_undistorted'
    for p in (dst,grids,raw):p.mkdir(exist_ok=True,parents=True)
    t=time.perf_counter();e=model.predictor;m=model.model;rows=[]
    for i,rgb,c in inputs(b,s):
        label=dst/(str(i)+'.npz');cells=grids/label.name;photo=raw/(str(i)+'.png')
        if not all(p.is_file() for p in (label,cells,photo)):
            h,w=rgb.shape[:2];H,L=[int(x*1024/max(h,w)+.5)for x in(h,w)]
            grid=np.stack(np.meshgrid(np.arange(16,L,32),np.arange(16,H,32)),axis=-1).reshape(-1,2).astype('f4')
            e.set_image(sm._rgb(rgb));z=e.get_image_embedding()
            native=sm._grids(m.sam_mask_decoder,z,e._features['high_res_feats'])
            maps={k:x.detach().cpu().numpy().astype('<f2')for k,x in native.items()}
            npz(cells,**maps,rgb=np.array(rgb.shape),sha=digest(rgb))
            x=torch.tensor(grid,device='cuda')*torch.tensor([1024/L,1024/H],device='cuda')
            y=[];quality=[]
            for q in x.split(32):
                se,de=m.sam_prompt_encoder(points=(q[:,None],torch.ones((len(q),1),device='cuda',dtype=torch.int)),boxes=None,masks=None)
                logits,scores,_,_=m.sam_mask_decoder(image_embeddings=z,image_pe=m.sam_prompt_encoder.get_dense_pe(),sparse_prompt_embeddings=se,dense_prompt_embeddings=de,multimask_output=True,repeat_image=len(q)>1,high_res_features=e._features['high_res_feats'])
                logits=F.interpolate(logits,size=(round(H/4),round(L/4)),mode='bilinear',align_corners=False)
                y.append(logits[torch.arange(len(q),device='cuda'),scores.argmax(1)]>0);quality.append(scores.max(1).values)
            signals=torch.cat(y).cpu().numpy();scores=torch.cat(quality).cpu().numpy()
            assert np.isfinite(scores).all()
            e.reset_predictor()
            Image.fromarray(rgb).save(photo,compress_level=1)
            npz(label,xy=grid/4,shape=[h,w],signal=np.packbits(signals,axis=-1),quality=scores,w=signals.shape[2],encoder=digest(z.cpu().numpy()),rgb=digest(rgb))
        with np.load(label)as p,np.load(cells)as z:
            assert str(p['rgb'])==digest(rgb)==str(z['sha'])
            assert z['native'].shape==(32,256,256)and z['encoder'].shape==(256,64,64)
            rows.append(dict(view=i,rgb=digest(rgb),size=c['size'],signals=digest(p['signal']),prompts=len(p['xy']),native=digest(z['native']),encoder=digest(z['encoder'])))
        print(s,i,round(time.perf_counter()-t,2),flush=True)
    assert len(rows)==15
    save(K/'input'/f'{s}.json',dict(scene=s,views=rows,seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    save(Q/'metrics/plan.json',plan)
    model=sm.SAM2('cuda');assert not model.model.training and not any(p.requires_grad for p in model.model.parameters())
    assert digest(Path(model.checkpoint).read_bytes())=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
    for s in sys.argv[1:] or scenes:
        if not (K/'input'/f'{s}.json').exists():fit(s,model)
        torch.cuda.empty_cache()
