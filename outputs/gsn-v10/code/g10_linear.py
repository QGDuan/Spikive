"""Exact 16 simultaneous mask renders through the frozen 2DGS forward pass.

A detached mask tensor, never an embedding under optimization, occupies the
rasterizer's 32 auxiliary channels. Each bit is paired with its complement,
so every row has exact squared norm 16. The unmodified rasterizer normalizes
the row by 4. A threshold of .125 is therefore exactly RGB's .5. Compare
the first three channels against RGB in every call, and also check alpha.
"""
from g10_common import *
from collections import defaultdict
from types import SimpleNamespace

def project(R,labels,qs,pred,checks):
    import non_diff_mechanism
    jobs=defaultdict(dict);lookup={};centers={};out={};masks={};coverage={}
    for i,q in enumerate(qs):
        idx=q['idx']
        for v,(gt,neg)in labels[idx][-1].items():
            if (idx,v)not in masks:
                y=torch.as_tensor(gt,device='cuda')
                masks[idx,v]=(y,torch.zeros_like(y)if neg is None else torch.as_tensor(neg,device='cuda'),int(gt.sum()),neg is not None)
            for tag,ids in pred.items():
                hits=ids[i];h=sha(hits)
                jobs[v].setdefault((idx,h),hits)
                lookup[tag,i,v]=idx,h,v
                if q['direction']=='A' and q['click']==0:centers[idx,h,v]=None
    c=non_diff_mechanism._C
    orig=c.rasterize_gaussians
    state=SimpleNamespace(sf=None)
    def capture(*args):
        ans=orig(*args);state.sf=ans[2];return ans
    field=R.m._semantic
    try:
        R.m._semantic=torch.empty((len(R.rgb),32),device='cuda')
        buf=R.m._semantic
        c.rasterize_gaussians=capture
        for v,items in jobs.items():
            queue=list(items.items())
            for pos in range(0,len(queue),16):
                pack=queue[pos:pos+16];size=len(pack)
                ids=np.concatenate([s for k,s in pack])
                cols=np.repeat(np.arange(size),[len(s)for k,s in pack])
                buf[:,:16].zero_()
                buf[torch.as_tensor(ids,dtype=torch.long,device='cuda'),torch.as_tensor(cols,dtype=torch.long,device='cuda')]=1.
                torch.sub(1.,buf[:,:16],out=buf[:,16:])
                R.rgb.copy_(buf[:,:3])
                frame=R.render(R.camera(v),R.m,R.pipe,R.bg,override_color=R.rgb)
                alpha=frame['rend_alpha'][0]
                if pos==0:assert sha(alpha.cpu().numpy())==checks[v],v
                x=state.sf[:size]
                assert state.sf.shape[0]==32
                m=min(size,3)
                match=torch.all((frame['render'][:m]>=.5)==(x[:m]>=.125))
                ok=torch.isfinite(alpha).all() & torch.isfinite(x).all() & match
                pixels=x>=.125
                refs=[masks[idx,v]for (idx,h),_ in pack]
                gt=torch.stack([r[0]for r in refs])
                neg=torch.stack([r[1]for r in refs])
                stats=torch.stack([(pixels & gt).sum((1,2)),pixels.sum((1,2)),(pixels & neg).sum((1,2)),((alpha>=.5)&gt).sum((1,2)),ok.expand(size)],dim=1).cpu().numpy()
                want=[j for j,((idx,h),_) in enumerate(pack)if(idx,h,v)in centers]
                if want:
                    chosen=pixels[want].cpu().numpy().reshape(len(want),-1)
                    for j,val in zip(want,np.packbits(chosen,axis=1)):
                        idx,h=pack[j][0]
                        centers[idx,h,v]=val
                for ((idx,h),_),(_,_,actual,dtu),(hit,count,bleed,cov,ok)in zip(pack,refs,stats):
                    assert ok and actual>0
                    hit,count,bleed,cov=map(int,(hit,count,bleed,cov))
                    out[idx,h,v]=dict(iou=hit/(count+actual-hit),precision=hit/max(1,count),recall=hit/actual,
                                      px=count,gt_px=actual,fp=count-hit,fn=actual-hit,
                                      coverage=cov/actual,bleed=bleed if dtu else '')
                del frame,pixels,gt,neg,x
                state.sf=None
            R.cam.clear()
    finally:
        R.m._semantic=field
        c.rasterize_gaussians=orig
    return {k:out[v]for k,v in lookup.items()},{k:centers[v]for k,v in lookup.items()if v in centers}
