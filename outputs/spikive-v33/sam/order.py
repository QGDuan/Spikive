"""Isolated inspection of the actual local SAM1/2 MLPs. No imports from the learning or evaluation workers."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
import os,sys,time,hashlib,inspect,json
from pathlib import Path
import cv2,torch as t,numpy as np,pandas as pd
D=Path(__file__).resolve().parent
P=D.parents[1]/'spikive-v32/judge/probe'
G=Path(_sp_project)
sys.path[:0]=[str(G),str(G/'libs')]
cv2.setNumThreads(1);t.set_num_threads(1)
t.cuda.set_per_process_memory_fraction(.42 if sys.argv[1]=='sam1'else .24)
def hd(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()if hasattr(hashlib,'file_digest')else digest(f)
def digest(f):
 h=hashlib.sha256()
 while x:=f.read(2**20):h.update(x)
 return h.hexdigest()
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def iou(a,b):return (a&b).sum()/max(1,(a|b).sum())
@t.inference_mode()
def run(which):
 state={};out=D/which;out.mkdir(exist_ok=True)
 if which=='sam2':
    from core.gsn_features.sam_family import SAM2
    f=SAM2('cuda');p=f.predictor;dec=f.model.sam_mask_decoder;checkpoint=f.checkpoint
 else:
    from segment_anything import build_sam
    from segment_anything.utils.transforms import ResizeLongestSide
    checkpoint=G/'libs/segment_anything/sam_vit_h_4b8939.pth'
    m=build_sam(checkpoint).eval().requires_grad_(False).cuda()
    dec=m.mask_decoder;reshape=ResizeLongestSide(m.image_encoder.img_size)
 def capture(k):
    def hook(module,inputs,val): state[k]=val.detach()
    return hook
 for i,mh in enumerate(dec.output_hypernetworks_mlps):mh.register_forward_hook(capture(i))
 dec.output_upscaling[-1].register_forward_hook(capture('field'))
 dec.iou_prediction_head.register_forward_hook(capture('quality'))
 def decoder(img_coords,lab,multi=True):
    state.clear()
    coords=np.asarray(img_coords,'f4');lab=np.array(lab,'i4')
    t.cuda.synchronize();tic=time.monotonic_ns()
    if which=='sam2':
        xyz=p._transforms.transform_coords(t.as_tensor(coords,device='cuda'),normalize=True,orig_hw=(h,w))
        mask,quality,low=p._predict(point_coords=xyz,point_labels=t.as_tensor(lab,device='cuda'),multimask_output=multi)
    else:
        xy=t.as_tensor(reshape.apply_coords(coords,(h,w)),device='cuda',dtype=t.float32)
        sparse,dense=m.prompt_encoder((xy,t.as_tensor(lab,device='cuda')),None,None)
        low,quality=dec(embedding,m.prompt_encoder.get_dense_pe(),sparse,dense,multi)
        mask=m.postprocess_masks(low,shape,(h,w))>m.mask_threshold
    t.cuda.synchronize();dt=(time.monotonic_ns()-tic)/1.e6
    proj=t.stack([state[z] for z in range(4)],1)
    grid=state['field'];scores=state['quality']
    assert list(proj.shape[1:])==[4,32]and list(grid.shape[1:])==[32,256,256]
    original=(proj@grid.flatten(2)).reshape(-1,4,256,256)
    if which=='sam2':original=original.clamp(-32,32)
    idx=[]
    for n in range(len(coords)):
        for k in range(quality.shape[1]):
            err=(original[n]-low[n,k]).abs().amax((1,2))
            ix=int(err.argmin());idx.append(ix);assert err[ix]<2e-4 and abs(float(quality[n,k]-scores[n,ix]))<1e-5
            if multi:assert ix==k+1
    return mask.cpu().numpy().astype(bool),quality.cpu().numpy(),dt,idx,proj.cpu().numpy(),grid,scores.cpu().numpy()
 source=pd.read_csv(P/'references.csv').query('source==1')
 meta=pd.read_csv(P/'images.csv').set_index(['scene','view'])
 rows=[];spec=[];raw={};art={}
 for (s,v),group in sorted(source.groupby(['scene','view']),key=lambda x:x[0]!=('d_kitchen',9)):
    path=meta.loc[s,v].source;assert hd(path)==meta.loc[s,v].image_sha
    rgb=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2]
    if which=='sam2':p.set_image(rgb)
    else:
        a=reshape.apply_image(rgb);shape=a.shape[:2]
        inp=t.as_tensor(a,device='cuda').permute(2,0,1).contiguous()[None]
        embedding=m.image_encoder(m.preprocess(inp))
    for z in group.itertuples():
        b,sc,dt,idx,_,_,_=decoder([[[z.x,z.y]]],[[1]])
        masks=b[0];sc=sc[0]
        area=masks.sum((1,2));k=int(sc.argmax())
        a0,a1,a2=np.argsort(area)
        u,v1,w1=masks[a0],masks[a1],masks[a2]
        frac=lambda a,b:float((a&~b).sum()/max(1,a.sum()))
        dense=bool(not(u&~v1).any() and not(v1&~w1).any())
        rows.append(dict(scene=s,view=v,i=z.i,sha=sha(np.packbits(masks[k])),rank=int(np.where(np.argsort(area)==k)[0][0])+1,order=str(tuple((np.argsort(area)+1).tolist())),nested=dense,small_out_mid=frac(u,v1),mid_out_large=frac(v1,w1),small_out_large=frac(u,w1)))
    if which=='sam2':p.reset_predictor()
    print(s,v,len(rows),flush=True)
 x=pd.DataFrame(rows);y=pd.read_csv(out/'single.csv')
 assert len(x)==182 and (x.sha==y.sha).all()
 x.to_csv(out/'order.csv',index=False)
 print(which,x.nested.sum(),x.order.value_counts(),x['rank'].value_counts(),x[['small_out_mid','mid_out_large','small_out_large']].mean())
if __name__=='__main__':run(sys.argv[1])
