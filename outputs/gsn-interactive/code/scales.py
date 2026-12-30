"""Compile a small bank of overlapping, multi-view 3D candidates from the training cameras only."""
import sys,json
from pathlib import Path
import torch
import numpy as np
import cv2
from dtu_scene import config

@torch.no_grad()
def propose(sam,bgr):
    h,w=bgr.shape[:2]
    nh=round(h*1024/w)
    rgb=cv2.resize(bgr[:,:,::-1],(1024,nh))
    img=torch.as_tensor(rgb,device='cuda').permute(2,0,1)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        enc=sam.image_encoder(sam.preprocess(img)[None])
    xy=np.stack(np.meshgrid(np.arange(16,1024,32),np.arange(16,nh,32)),axis=-1).reshape(-1,2)
    logits=[]
    for q in torch.as_tensor(xy,dtype=torch.float32,device='cuda').split(48):
        se,de=sam.prompt_encoder(points=(q[:,None],torch.ones((len(q),1),device=q.device)),boxes=None,masks=None)
        lo,score=sam.mask_decoder(image_embeddings=enc.float(),image_pe=sam.prompt_encoder.get_dense_pe(),sparse_prompt_embeddings=se,dense_prompt_embeddings=de,multimask_output=True)
        m=score>.67
        lo=lo[m][:,:round(nh/4)]
        a=(lo>0).sum((1,2))
        stability=(lo>.8).sum((1,2))/(lo>-.8).sum((1,2)).clamp_min(1)
        good=(stability>.75)&(a>=32)&(a<lo[0].numel()*.65) if len(lo) else a.bool()
        logits.append((lo[good],(.7*score[m][good]+.3*stability[good])))
    m,q=[torch.cat(z) for z in zip(*logits)]
    if not len(q):return np.empty((0,1,1)),np.empty(0)
    a=(m>0).flatten(1).half()
    cross=(a@a.T).float()
    size=a.sum(1,dtype=torch.float)
    iou=cross/(size[:,None]+size-cross).clamp_min(1)
    conflict=(iou>.82).cpu().numpy()
    picked=[]; used=np.zeros(len(m),bool)
    for j in torch.argsort(q,descending=True).tolist():
        if used[j]:continue
        used|=conflict[j];picked.append(j)
        if len(picked)>=112:break
    return m[picked].cpu().numpy(),q[picked].cpu().numpy()

def compile_groups(obs,archive,out):
    conf=obs['conf'][archive['idx']].astype('f4')
    source=archive['src'].astype('i4')
    q=archive['q'].astype('f4')
    masks=np.unpackbits(archive['bits'],axis=1,count=conf.shape[1])
    accept=(conf>.06)
    m=masks*accept[source]
    keep=m.sum(1)>=24
    m=m[keep];masks=masks[keep];q=q[keep];source=source[keep]
    n=m.shape[1]
    ix=np.random.default_rng(24).choice(n,min(n,24000),replace=False)
    x=torch.tensor(m[:,ix],dtype=torch.float16,device='cuda')
    v=torch.tensor(accept[:,ix],dtype=torch.float16,device='cuda')
    hit=(x@x.T).float()
    vis=(x@v.T).float()[:,source]
    cross=(hit/(vis+vis.T-hit).clamp_min(1)*(hit>=3)).cpu().numpy()
    matches=[]
    for a in range(len(conf)):
        possible=np.flatnonzero(source==a)
        if not len(possible):continue
        best=possible[np.argmax(cross[:,possible],axis=1)]
        matches.append(best)
    match=np.stack(matches,1)
    values=cross[np.arange(len(cross))[:,None],match]
    ok=(values>=.53)
    rank=(values*ok*q[match]).sum(1)
    items=np.argsort(-rank)
    block=np.zeros(len(m),bool)
    cand=[]; stats=[]
    for i in items:
        if block[i] or ok[i].sum()<3:continue
        j=match[i,ok[i]]
        wt=conf[source[j]]*q[j,None]
        mass=wt.sum(0)
        yes=(masks[j]*wt).sum(0)
        ids=np.flatnonzero((yes>=.53*mass)&(yes>=.27))
        if len(ids)<25 or len(ids)>n*.70:continue
        block[cross[i]>.65]=True
        block[j]=True
        cand.append(ids.astype('i4'))
        stats.append((len(j),np.mean(values[i,ok[i]]),np.mean(q[j])))
    row=np.cumsum([0]+[len(a) for a in cand],dtype='i4')
    np.savez_compressed(out,ptr=row,ids=np.concatenate(cand) if cand else np.empty(0,'i4'),stats=np.asarray(stats,dtype='f4'),views=obs['views'][archive['idx']])
    print('bank',len(m),len(cand),row[-1],flush=True)

@torch.no_grad()
def run(base,keys):
    cfg=config(Path(__file__).with_name('frozen')/'dtu24.json')
    sys.path.insert(0,str(cfg['project']))
    from libs.segment_anything import build_sam_vit_h
    model=build_sam_vit_h(str(cfg['project']/'libs/segment_anything/sam_vit_h_4b8939.pth')).cuda().eval().requires_grad_(False)
    for name in keys:
        r=base/'scenes'/name
        if not (r/'data/observations.npz').is_file():continue
        obs=dict(np.load(r/'data/observations.npz'))
        a=r/'hypotheses.npz'
        if not a.exists():
            loc=obs['locations'];views=obs['views']
            idx=np.rint(np.linspace(0,len(views)-1,min(15,len(views)))).astype(int)
            src=[];bits=[];quality=[]
            for j,t in enumerate(idx):
                im=cv2.imread(str(r/f'scene/images_undistorted/{views[t]:04d}.png'))
                h,w=im.shape[:2]
                m,q=propose(model,im)
                print(name,t,int(views[t]),len(q),flush=True)
                x,y=loc[t].astype('i4').T
                for mask,score in zip(m,q):
                    field=cv2.resize(mask,(w,h),interpolation=cv2.INTER_LINEAR)
                    bits.append(np.packbits(field[y,x]>0))
                    quality.append(score);src.append(j)
            np.savez_compressed(a,bits=np.stack(bits),q=quality,src=src,idx=idx)
        compile_groups(obs,dict(np.load(a)),r/'bank.npz')
if __name__=='__main__':
    cv2.setNumThreads(1)
    run(Path(sys.argv[1]),sys.argv[2:])
