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
        rows.append(dict(scene=s,view=v,i=z.i,name=z.name,x=z.x,y=z.y,ms=dt,top=k,shape=str(tuple(idx)),
            **{f'area{i}':int(area[i]) for i in range(3)},**{f'score{i}':float(sc[i]) for i in range(3)},
            strict=bool(area[0]<area[1]<area[2]),nested=bool(np.all(~masks[0]|masks[1])and np.all(~masks[1]|masks[2])),
            hit=int(masks[k,z.y,z.x]),sha=sha(np.packbits(masks[k])),same=bool(sha(np.packbits(masks[k]))==z.ref)))
    if s=='d_kitchen'and v==9:
        cap,can,other=[134,17],[144,54],[232,159]
        cases=[('cap',[[cap]],[[1]]),('body',[[can]],[[1]]),('other',[[other]],[[1]]),('two_pos',[[cap,can]],[[1,1]]),('cap_neg',[[cap,can]],[[1,0]]),('two_objs',[[cap,other]],[[1,1]]),('batch',[[cap],[other]],[[1],[1]])]
        last=None
        for label,pts,lab in cases:
            for multi in [True,False]:
                b,q,dt,idx,hyper,field,scores=decoder(pts,lab,multi)
                tag=label+('_three'if multi else'_one')
                art[tag]=b;art[tag+'_mlp']=hyper
                if multi and label=='cap':last=(t.tensor(hyper,device='cuda'),field.clone())
                if multi and label=='body':
                    a,b0=last
                    u=t.as_tensor(hyper,device='cuda')
                    def dots(x,y):return ((x@y.flatten(2)).view(4,256,256)>0).cpu().numpy()
                    for lab1,x0,x1 in [('CC',a,b0),('BB',u,field),('CB',a,field),('BC',u,b0)]:art[lab1]=dots(x0,x1)
                for n in range(len(pts)):
                    k=q[n].argmax()
                    for j,bits in enumerate(b[n]):
                        spec.append(dict(prompt=label,multi=multi,batch=n,token=idx[n*len(b[n])+j],chosen=int(k==j),quality=q[n,j],pixels=int(bits.sum()),cap=int(bits[17,134]),body=int(bits[54,144]),other=int(bits[159,232]),ms=dt))
        for label,n in [('cap',0),('other',1)]:
            print('batch vs single',label,[round(iou(x,y),6)for x,y in zip(art[label+'_three'][0],art['batch_three'][n])])
        np.savez_compressed(out/'clicks.npz',**art);pd.DataFrame(spec).to_csv(out/'kitchen.csv',index=False)
        del last
    if which=='sam2':p.reset_predictor()
    if len(rows)%20<3:print(s,v,len(rows),flush=True)
 x=pd.DataFrame(rows);assert len(x)==182
 x.to_csv(out/'single.csv',index=False)
 stats=dict(name=which,checkpoint=hd(checkpoint),decoder=hd(inspect.getfile(type(dec))),layers=[(l.in_features,l.out_features)for l in dec.output_hypernetworks_mlps[0].layers],
    strict=int(x.strict.sum()),nested=int(x.nested.sum()),picks=x.top.value_counts().to_dict(),hits=int(x.hit.sum()),time_median=x.ms.median(),max_cuda_reserved=t.cuda.max_memory_reserved()/2**20,
    matching_SAM2=int(x.same.sum()),dynamic_single=bool(getattr(dec,'dynamic_multimask_via_stability',False)))
 print(stats);(out/'result.json').write_text(json.dumps(stats,indent=1))
if __name__=='__main__':run(sys.argv[1])

