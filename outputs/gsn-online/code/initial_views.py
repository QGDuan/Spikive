"""One unchanged teacher sample per point. Select before training, never during it."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from pathlib import Path
from PIL import Image

def donors(workspace,tracks,seed=24,workers=1):
    d=tracks;root=Path(workspace)
    cam=np.repeat(np.arange(len(d['names'])),np.diff(d['ptr']))
    frames,exposure=np.unique(d['exposure'],return_inverse=True)
    group=exposure[cam];ids=d['pids'];p=ids.argsort()
    point=p[np.searchsorted(ids[p],d['track'])]
    assert np.array_equal(d['track'],ids[point])
    # Access only the explicitly retained training stems. No access to other teachers.
    uv=d['uv'].astype('i8')
    x=np.empty((len(cam),32),'f4');rgb=np.empty((len(cam),3),'f4')
    if not 1<=workers<=16:raise ValueError('expected 1 to 16 loader threads')
    selected=set(d['names'])
    photos={p.stem:p for p in (root/'images_undistorted').iterdir() if p.stem in selected and p.is_file()}
    def read(j):
        # Disjoint slices, no shared sums or updates. Keep the same tie break
        # below regardless of which training frame finishes first.
        name=d['names'][j]
        s=slice(*d['ptr'][j:j+2]);u,v=uv[s].T
        try:teacher=torch.load(root/f'semantics/{name}.pt',weights_only=True,map_location='cpu',mmap=True)
        except RuntimeError:teacher=torch.load(root/f'semantics/{name}.pt',weights_only=True,map_location='cpu')
        assert teacher.shape[0]==32
        x[s]=teacher[:,v,u].T.numpy()
        with Image.open(photos[name]) as f:
            if tuple(teacher.shape[1:])!=f.size[::-1]:raise ValueError('photo and teacher dimensions differ')
            rgb[s]=np.asarray(f.convert('RGB'))[v,u]
    with ThreadPoolExecutor(max_workers=workers)as pool:list(pool.map(read,range(len(d['names']))))
    norm=np.linalg.norm(x,axis=1);valid=np.flatnonzero(np.isfinite(norm)&(norm>1e-10))
    # Among multiple projections of the same exposure, prefer low reprojection residuals.
    order=valid[np.argsort(d['error'][valid],kind='stable')]
    _,first=np.unique(point[order]*len(frames)+group[order],return_index=True)
    obs=order[first]
    length=np.bincount(point[obs],minlength=len(ids));start=np.r_[0,length.cumsum()]
    count=len(ids);keep=np.flatnonzero(length>=2)
    if len(keep)<2:raise ValueError('need at least two multiview tracks')
    color=np.zeros((count,3),'u1')
    donor=np.zeros((count,2),'i8')
    rng=np.random.default_rng(seed)
    for l in np.unique(length[length>=2]):
        ti=np.flatnonzero(length==l)
        col=obs[start[ti,None]+np.arange(l)]
        assert np.all(np.diff(np.sort(group[col],1),axis=1)>0)
        color[ti]=rgb[col].mean(axis=1).round().astype('u1')
        # Linear in track length. For unit features, the cosine medoid
        # maximizes the dot product with the unnormalized sum of samples.
        z=x[col].astype('f8');z/=np.linalg.norm(z,axis=-1,keepdims=True)
        score=np.sum(z*z.sum(1,keepdims=True),axis=2)
        tied=np.isclose(score,score.max(1,keepdims=True),rtol=0,atol=1e-10)
        perm=rng.random(score.shape)
        row=np.arange(len(ti))
        donor[ti,0]=col[row,perm.argmax(1)]
        donor[ti,1]=col[row,np.where(tied,perm,-1.).argmax(1)]
    where=donor[keep];feat=x[where]
    assert np.isfinite(feat).all()
    return dict(xyz=d['xyz'][keep],ids=ids[keep],rgb=color[keep],obs=where,
                view=d['names'][cam[where]],uv=uv[where],features=feat,length=length[keep])

def write_ply(out,records,representative=False):
    from plyfile import PlyData,PlyElement
    fields=[(k,'<f4')for k in ['x','y','z','nx','ny','nz']]+[(k,'u1')for k in ['red','green','blue']]+[(f'semantic_{i}','<f4')for i in range(32)]
    a=np.zeros(len(records['xyz']),dtype=fields)
    for k,r in zip('xyz',records['xyz'].T):a[k]=r
    for k,r in zip(['red','green','blue'],records['rgb'].T):a[k]=r
    for k,r in enumerate(records['features'][:,int(representative)].T):a[f'semantic_{k}']=r
    # Preserve exact float32 of the selected teacher, including the last bit.
    with Path(out).open('xb') as fp:PlyData([PlyElement.describe(a,'vertex')],text=False,byte_order='<').write(fp)
