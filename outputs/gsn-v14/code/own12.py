"""Self stimulation of each prompt-capable encoder on the training split only.
Keep sparse responses for synapse training, never used in online inference."""
import sys,os,time,hashlib
from pathlib import Path
from a11_pixels import PROJECT,workspace,sam_model_registry,SamFeatureExtractor,sha,digest,torch,np,plan,load_image
from core.gsn_features.sam_family import SAM2
from torch.nn.functional import interpolate
multi=bool(os.getenv('MULTI12'))
dest=Path(os.environ['R12'])/('stim3' if multi else 'stim')
@torch.inference_mode()
def run(t):
    assert t in ('sam1','sam2')
    torch.cuda.set_per_process_memory_fraction(.37)
    torch.set_num_threads(2)
    if t=='sam1':
        ck=PROJECT/'libs/segment_anything/sam_vit_h_4b8939.pth'
        assert digest(ck)=='a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e'
        with torch.device('cuda'):m=sam_model_registry['vit_h']()
        m.load_state_dict(torch.load(ck,mmap=True,map_location='cpu',weights_only=True),strict=True)
        m.cuda().eval().requires_grad_(False)
        e=SamFeatureExtractor(m);e.upscale.eval().requires_grad_(False)
        pe=m.prompt_encoder
    else:
        wrapper=SAM2('cuda');m=wrapper.model;e=wrapper.predictor;pe=m.sam_prompt_encoder
    assert not m.training and not any(p.requires_grad for p in m.parameters())
    for sc,d in plan.items():
        path=dest/t/sc;path.mkdir(exist_ok=True,parents=True)
        assert len(d['train'])==15 and set(d['train']).isdisjoint(d['test'])
        for v in d['train']:
            out=path/f'{v}.npz'
            if out.is_file():continue
            tic=time.perf_counter()
            rgb=load_image(workspace(sc)/'images_undistorted'/d['files'][str(v)])
            h,w=rgb.shape[:2]
            H,W=[int(x*1024/max(h,w)+.5) for x in (h,w)]
            grid=np.stack(np.meshgrid(np.arange(16,W,32),np.arange(16,H,32)),axis=-1).reshape(-1,2).astype('f4')
            x=torch.tensor(grid,device='cuda')
            if t=='sam1':
                e.set_image(rgb,image_format='RGB')
                z=e.get_features()
            else:
                e.set_image(rgb)
                z=e.get_image_embedding()
                x=x*torch.tensor([1024/W,1024/H],device='cuda')
            y=[];scores=[]
            for q in x.split(32):
                se,de=pe(points=(q[:,None],torch.ones((len(q),1),device='cuda',dtype=torch.int)),boxes=None,masks=None)
                inp=dict(image_embeddings=z,image_pe=pe.get_dense_pe(),sparse_prompt_embeddings=se,dense_prompt_embeddings=de,multimask_output=True)
                if t=='sam1':
                    logits,s=m.mask_decoder(**inp);logits=logits[:,:,:round(H/4),:round(W/4)]
                else:
                    logits,s,_,_=m.sam_mask_decoder(**inp,repeat_image=len(q)>1,high_res_features=e._features['high_res_feats'])
                    logits=interpolate(logits,size=(round(H/4),round(W/4)),mode='bilinear',align_corners=False)
                assert s.shape==(len(q),3)
                if multi:
                    y.append(logits.flatten(0,1)>0)
                    scores.append(s.flatten())
                else:
                    y.append(logits[torch.arange(len(q),device='cuda'),s.argmax(1)]>0);scores.append(s.max(1).values)
            signals=torch.cat(y).cpu().numpy()
            quality=torch.cat(scores).float().cpu().numpy()
            if t=='sam2':e.reset_predictor()
            assert np.isfinite(quality).all()
            with out.with_suffix('.part').open('wb') as f:
                np.savez(f,xy=(grid.repeat(3,0)if multi else grid)/4,shape=[h,w],signal=np.packbits(signals,axis=-1),quality=quality,w=signals.shape[2],encoder=sha(z.cpu().numpy()),rgb=sha(rgb))
            out.with_suffix('.part').replace(out)
            print(t,sc,v,len(grid),round(time.perf_counter()-tic,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':run(sys.argv[1])
