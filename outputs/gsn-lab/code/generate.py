"""Cache SAM decoder outputs prompted only on the 15 training images.
Grid files are independent of all test clicks. The optional direct-prompt data
is a separate reference method that needs the frozen teacher at query time.
"""
from common import *
from libs.segment_anything.utils.transforms import ResizeLongestSide
from libs.segment_anything import build_sam_vit_h
import time
LAB=Path(__file__).resolve().parents[1]
def trials(r):
    if r.name in PAIRS:
        src=PAIRS[r.name][0]
        pick=np.load(r/'obs'/f'pick{src}.npz')['ids']
        return [(info['idx'],j,int(pick[y,x])) for info,a,pts in entries(r) for j,(x,y) in enumerate(pts)]
    with (ROOT/'metrics/dtu_pulse.csv').open(encoding='utf-8-sig') as stream:
        return [(int(t['idx']),0,int(t['seed'])) for t in csv.DictReader(stream) if t['scene']==r.name and t['view']=='23' and t['method']=='ray_instant_snn']
def extra_obs(r):
    o=dict(np.load(r/'data/observations.npz'))
    ix=np.rint(np.linspace(0,len(o['views'])-1,15)).astype(int)
    assert not set(o['views'])&set(json.loads((r/'meta.json').read_text())['pair'])
    return {k:o[k][ix] for k in ['views','locations','conf']}
def observations(r):
    o=dict(np.load(r/'data/observations.npz'))
    ix=np.load(r/'hypotheses.npz')['idx'].astype(int)
    assert not set(o['views'][ix])&set(PAIRS.get(r.name,[23,43,1,14] if r.name=='scan97' else [23,43]))
    return {k:o[k][ix] for k in ['views','locations','conf']}
@torch.no_grad()
def make(base,external=None):
    cv2.setNumThreads(1);torch.set_num_threads(1)
    c=config(base/'scenes/truck/config.json')
    model=build_sam_vit_h(str(c['project']/'libs/segment_anything/sam_vit_h_4b8939.pth')).cuda().eval().requires_grad_(False)
    resize=ResizeLongestSide(model.image_encoder.img_size)
    for key in (list(external) if external else list(PAIRS)+['scan24','scan97']):
        r=base.parent/'stop/more'/key if external else base/'scenes'/key
        w=base/'lab'/key;w.mkdir(exist_ok=True,parents=True)
        obs=extra_obs(r) if external else observations(r)
        seeds=None if external else np.array([a[2] for a in trials(r)],dtype='i4')
        start=time.time()
        for k,ix in enumerate(obs['views']):
            fn=w/f'grid{ix}.npz';dg=w/f'direct{ix}.npz'
            if fn.is_file() and (external or dg.is_file()):continue
            im=getimage(r,int(ix));img=resize.apply_image(im)
            h,z=img.shape[:2]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                enc=model.image_encoder(model.preprocess(torch.as_tensor(img,device='cuda').permute(2,0,1).contiguous())[None])
            grid=np.stack(np.meshgrid(np.arange(16,z,32),np.arange(16,h,32)),axis=-1).reshape(-1,2).astype('f4')
            points=None if external else resize.apply_coords(obs['locations'][k,seeds.clip(0)].astype('f4'),im.shape[:2]).astype('f4')
            for target,xy in [(fn,grid),(dg,points)]:
                if (external and target==dg) or target.exists():continue
                ms=[];qs=[];st=[]
                for q in torch.as_tensor(xy,device='cuda').split(48):
                    se,de=model.prompt_encoder(points=(q[:,None],torch.ones((len(q),1),device='cuda',dtype=torch.int)),boxes=None,masks=None)
                    lo,s=model.mask_decoder(image_embeddings=enc.float(),image_pe=model.prompt_encoder.get_dense_pe(),sparse_prompt_embeddings=se,dense_prompt_embeddings=de,multimask_output=True)
                    lo=lo[:,:,:round(h/4)]
                    m=(lo>0)
                    # Keep all three masks for direct clicks, top predicted quality on the blind grid.
                    if target==fn:
                        ii=torch.arange(len(q),device='cuda');jj=s.argmax(1)
                        lo=lo[ii,jj][:,None];m=m[ii,jj][:,None];s=s[ii,jj][:,None]
                    st.append(((lo>.8).sum((2,3))/(lo>-.8).sum((2,3)).clamp_min(1)).cpu().numpy())
                    ms.append(np.packbits(m.cpu().numpy(),axis=-1));qs.append(s.cpu().numpy())
                kw={'seeds':seeds} if target==dg else {}
                np.savez_compressed(target,pts=xy,quality=np.concatenate(qs),stable=np.concatenate(st),masks=np.concatenate(ms),dims=im.shape[:2],size=[h,z],**kw)
            if k%5==4:print(key,k+1,'cameras',round(time.time()-start,2),flush=True)
if __name__=='__main__':make(Path(sys.argv[1]))
