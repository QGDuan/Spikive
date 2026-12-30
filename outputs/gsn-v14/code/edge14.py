"""Keep an independent boundary ledger from the same RGB composites as eval12."""
from pathlib import Path
import sys,os
import numpy as np,cv2
cv2.setNumThreads(1)
def edge(pred,gt):
    thickness=max(1,round(np.hypot(*gt.shape)*.02))
    def band(m):
        a=cv2.erode(m.astype('u1'),np.ones((3,3),'u1'),iterations=thickness,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        return m&(a==0)
    a=band(gt);b=band(pred)
    hit=int((a&b).sum());p=int(b.sum());q=int(a.sum())
    return dict(biou=hit/max(1,p+q-hit),bp=hit/max(1,p),br=hit/max(1,q),boundary_fp=p-hit,boundary_fn=q-hit,strip_out=int((b&~gt).sum()),strip_in=int((a&~pred).sum()))
r=Path(__file__).with_name('rgb12.py').read_text()
content=r"""
raw=raw.replace('                want=[j','                measures=[edge(pr,gt0) for pr,gt0 in zip(pixels.cpu().numpy(),gt.cpu().numpy())]; it=iter(measures)\n                want=[j')
raw=raw.replace('out[idx,h,v]=dict(iou=', 'out[idx,h,v]=dict(**next(it),iou=')
env=dict(vars(renderer),edge=edge)
"""
exec(r.replace('env=dict(vars(renderer))',content))
