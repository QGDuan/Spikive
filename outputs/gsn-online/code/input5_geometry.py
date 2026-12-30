"""Read-only COLMAP observation audit. No point is fabricated from a PLY."""
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[3]
RUN = BASE/'work/interactive'
OUT = BASE/'outputs/gsn-online'
M = OUT/'metrics'
SCENES = ('horse','garden','room','lounge','truck','bonsai','scan97','scan24')


def workspace(sc):
    if sc not in SCENES:
        raise KeyError(sc)
    return {'scan97':RUN/'rbf/long/recovered/scan97',
            'scan24':RUN/'adaptive/resume24'}.get(sc, RUN/'scenes'/sc/'scene')


def stem(name):
    return Path(str(name)).stem


def group_map(names, exposure_ids=None, withheld=()):
    """Physical capture IDs are metadata, never inferred from equal camera poses."""
    ex = {stem(k):str(v) for k,v in (exposure_ids or {}).items()}
    names = [stem(n) for n in names]
    if len(names)!=len(set(names)):
        raise ValueError('duplicate image stems')
    if ex and set(names)-set(ex):
        raise ValueError('incomplete exposure metadata')
    if ex and any(stem(k) not in ex for k in withheld):
        raise ValueError('unknown held-out projection')
    held = {ex.get(stem(k),stem(k)) for k in withheld}
    return {n:ex.get(n,n) for n in names if ex.get(n,n) not in held}


def calibration(d):
    from libs.colmap.colmap import read_cameras_binary, read_images_binary
    cams = read_cameras_binary(d/'cameras.bin')
    img = read_images_binary(d/'images.bin')
    im = {stem(i.name):i for i in img.values()}
    assert len(im)==len(img)
    ready = [n for n,i in im.items() if (d/'images_undistorted'/i.name).is_file()
             and (d/'semantics'/(n+'.pt')).is_file()]
    return cams, im, sorted(ready)


def buffers(sc, names=None, exposure_ids=None, withheld=(), root=None):
    """Extract training-only sparse targets. Coordinates are COLMAP edge-origin pixels."""
    from libs.colmap.colmap import read_points3D_binary_dict
    d = Path(root) if root else workspace(sc)
    cams, im, ready = calibration(d)
    groups = group_map(ready if names is None else names, exposure_ids, withheld)
    names = sorted(groups)
    if not names or not set(names).issubset(ready):
        raise ValueError((sc,'requested images unavailable'))
    group, gid = np.unique([groups[n] for n in names],return_inverse=True)
    images = [im[n] for n in names]
    rot = np.array([f.qvec2rotmat() for f in images])
    trans = np.array([f.tvec for f in images])
    centers = -np.einsum('vji,vj->vi',rot,trans)
    intr = [cams[i.camera_id] for i in images]
    if any(c.model!='PINHOLE' for c in intr):
        raise ValueError('undistorted PINHOLE cameras required')
    K = np.stack([c.params for c in intr])
    dim = np.array([(c.width,c.height) for c in intr])
    pts = read_points3D_binary_dict(d/'points3D.bin') if (d/'points3D.bin').is_file() else {}
    n = len(pts)
    idx = np.fromiter(pts,'i8',count=n)
    lut = {i:k for k,i in enumerate(pts)}
    xyz = np.array([p.xyz for p in pts.values()],dtype='f8').reshape(-1,3)
    err = np.array([p.error for p in pts.values()])
    vis = np.zeros((len(names),n),bool)
    time_vis = np.zeros((len(group),n),bool)
    tracklen = np.array([len(p.image_ids) for p in pts.values()],dtype='i4')
    aliases = {f.id:j for j,f in enumerate(images)}
    raw = [[] for _ in names]
    for k,p in enumerate(pts.values()):
        for oid, ix in zip(p.image_ids,p.point2D_idxs):
            if oid in aliases:
                v = aliases[oid]
                if images[v].point3D_ids[ix] != p.id:
                    raise ValueError((sc,'inconsistent track',p.id,oid,ix))
                raw[v].append((k,ix))
                vis[v,k] = time_vis[gid[v],k] = True
    freq = time_vis.sum(0)
    linked = [int((i.point3D_ids>=0).sum()) for i in images]
    if pts and linked != list(map(len,raw)):
        raise ValueError((sc,'track mismatch',linked,list(map(len,raw))))
    rows = []
    ptr = [0]
    for v,img in enumerate(images):
        pi, k = np.array(raw[v],dtype='i8').reshape(-1,2).T
        uv = img.xys[k]
        local = xyz[pi]@rot[v].T + trans[v]
        z = local[:,2]
        projected = local[:,:2]/z[:,None]*K[v,:2]+K[v,2:]
        error = np.linalg.norm(projected-uv,axis=1)
        # Distinct observed ray directions constrain depth. Repeated projections
        # from one optical centre do not contribute extra parallax.
        rays = xyz[pi,None,:]-centers[None,:,:]
        rays /= np.maximum(np.linalg.norm(rays,axis=2,keepdims=True),1.e-12)
        cos = np.einsum('ij,ikj->ik',rays[:,v,:],rays)
        cos = np.clip(cos,-1,1)
        cos[:,v] = 1
        cos[~vis[:,pi].T]=1
        sin = np.sqrt((1-cos**2).clip(0,1)).max(1)
        angle = np.arcsin(sin)*180/np.pi
        times = freq[pi]
        w = (1.-1/times)*sin/(1+error**2)
        keep = (z>0)&(uv>=0).all(1)&(uv<dim[v]).all(1)&np.isfinite(error)
        rows.append(dict(track=idx[pi[keep]],uv=uv[keep],z=z[keep],projected=projected[keep],
                         error=error[keep],w=w[keep],angle=angle[keep],times=times[keep]))
        ptr.append(ptr[-1]+int(keep.sum()))
    out = dict(names=np.array(names),ptr=np.array(ptr,dtype='i8'),exposure=group[gid],
               centers=centers,rot=rot,K=K,dim=dim,pids=idx,xyz=xyz,
               point_error=err,length=tracklen,times_all=freq,
               linked=np.array(linked),n_registered=np.int32(len(im)))
    for k in rows[0]:
        typ = {'track':'i8','times':'i4'}.get(k,'f4')
        out[k] = np.concatenate([r[k] for r in rows]).astype(typ)
    assert np.isfinite(out['w']).all() and np.all(out['w']>=0) and np.all(out['w']<=1)
    return out


def save(sc):
    d = buffers(sc)
    path = M/f'input5_{sc}.npz'
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**d)
    tmp.replace(path)
    print(sc,len(d['names']),len(d['pids']),len(d['track']),int(d['linked'].sum()),
          'p50/mean error, median parallax, median w',
          [round(float(z),4) for z in (np.median(d['error']),d['error'].mean(),np.median(d['angle']),np.median(d['w']))] if len(d['w']) else None,flush=True)
    return d


if __name__=='__main__':
    for scene in SCENES:
        save(scene)
