"""V10 geometry deltas + the SAM2 field just learned by the V9 recipe. No exported teacher PLY is an input."""
import sys,os,json,numpy as np
from pathlib import Path
import r10_pack as optical
assert sys.w14_isolated
K=Path(os.environ['K'])
def field(s,key,n):
    assert key=='sam2'
    x=np.load(K/f'eval/features/{s}_sam2.npy',allow_pickle=False)
    assert x.shape==(n,32) and np.isfinite(x).all() and x.dtype==np.float32
    return x
optical.field=field
for s in optical.SCENES:
    h,x=optical.restore(s,'safe_sam2')
    folder=K/'ply'/s;folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'sam2.ply'
    with dest.open('xb') as f:f.write(h);x.tofile(f)
    info=dict(scene=s,teacher='sam2',n=len(x),bytes=len(h)+x.nbytes,header=len(h),ply_sha=optical.base.file_digest(h,x),geometry_sha=optical.base.sha(x[:,:61]),feature_sha=optical.base.sha(x[:,61:93]),path=s+'/sam2.ply')
    (folder/'sam2.json').write_text(json.dumps(info,indent=1))
    print(s,len(x),info['ply_sha'],flush=True)
