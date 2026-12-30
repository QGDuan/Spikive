"""Grouped leave-one-exposure-out ray triangulation using calibrated 2D tracks.

No training code, point cloud, stored triangulation errors, or target masks are
needed. The estimator accepts only reference observations and requested IDs.
Cameras use X_camera = R @ (X_world - C) and (fx,fy,cx,cy) in pixels.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import struct

import numpy as np


@dataclass(frozen=True)
class View:
    name: str
    exposure: str
    sensor: str
    R: np.ndarray
    C: np.ndarray
    K: np.ndarray
    ids: np.ndarray
    uv: np.ndarray


@dataclass(frozen=True)
class Observations:
    track: np.ndarray
    shot: np.ndarray
    lens: np.ndarray
    frame: np.ndarray
    uv: np.ndarray
    R: np.ndarray
    C: np.ndarray
    K: np.ndarray

    def subset(self, mask):
        frame, compact = np.unique(self.frame[mask], return_inverse=True)
        return Observations(self.track[mask], self.shot[mask], self.lens[mask],
                            compact, self.uv[mask], self.R[frame], self.C[frame], self.K[frame])


def quat_matrix(q):
    """COLMAP's scalar-first world-to-camera quaternion."""
    q = np.asarray(q, dtype='f8')
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1.e-12:
        raise ValueError('invalid camera rotation')
    w,x,y,z = q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])


def colmap_views(folder, *, shots=None, sensors=None, names=None):
    """Load only cameras.bin and images.bin for undistorted pinhole cameras.

    shots maps full image names to capture IDs. sensors distinguishes physical
    eyes, e.g. L and R. Virtual A/B projections of one eye share both IDs.
    Equal poses alone never establish a common exposure. If names is not
    supplied, use exactly the registered photos with an existing camera image
    and teacher file. Neither the image nor the teacher is opened.
    """
    def unpack(fp, fmt):
        fmt = '<'+fmt
        return struct.unpack(fmt, fp.read(struct.calcsize(fmt)))

    root = Path(folder)
    intr = {}
    with (root/'cameras.bin').open('rb') as fp:
        for _ in range(unpack(fp,'Q')[0]):
            key,kind,_,_ = unpack(fp,'iiQQ')
            if kind == 1:
                k = unpack(fp,'4d')
            elif kind == 0:
                f,cx,cy = unpack(fp,'3d')
                k = f,f,cx,cy
            else:
                raise ValueError('images must be undistorted PINHOLE or SIMPLE_PINHOLE')
            intr[key] = np.array(k,dtype='f8')
        if fp.read(1):
            raise ValueError('invalid camera table')
    observations = np.dtype([('uv','<f8',(2,)), ('id','<i8')])
    selected = []
    with (root/'images.bin').open('rb') as fp:
        for _ in range(unpack(fp,'Q')[0]):
            _,*pose,camera = unpack(fp,'i7di')
            raw = bytearray()
            while True:
                item = fp.read(1)
                if not item:
                    raise EOFError('unterminated image name')
                if item == b'\x00':
                    break
                raw += item
            name = raw.decode()
            n = unpack(fp,'Q')[0]
            a = np.frombuffer(fp.read(observations.itemsize*n),observations,count=n)
            if names is None:
                if not ((root/'images_undistorted'/name).is_file() and
                        (root/'semantics'/(Path(name).stem+'.pt')).is_file()):
                    continue
            elif name not in names:
                continue
            R = quat_matrix(pose[:4])
            C = -R.T@pose[4:]
            linked = a['id']>=0
            shot = name if shots is None else str(shots[name])
            eye = 'mono' if sensors is None else str(sensors[name])
            selected.append(View(name,shot,eye,R,C,intr[camera],a['id'][linked],a['uv'][linked]))
        if fp.read(1):
            raise ValueError('invalid image table')
    if names is not None and set(names)!={v.name for v in selected}:
        raise ValueError('unknown requested image')
    return sorted(selected,key=lambda v:v.name)


def collect(views):
    """Deduplicate virtual projections by capture, sensor and track.

    Always choose the lexically first available projection, then first index.
    The tie break does not use geometry quality or image coordinates.
    """
    views = sorted(views,key=lambda v:v.name)
    if not views or len(set(v.name for v in views))!=len(views):
        raise ValueError('empty or duplicate image names')
    for v in views:
        if v.uv.shape!=(len(v.ids),2) or np.any(v.ids<0) or not np.isfinite(v.uv).all():
            raise ValueError('invalid observation table')
    ix = np.repeat(np.arange(len(views)), [len(v.ids) for v in views])
    shots = np.unique([str(v.exposure) for v in views],return_inverse=True)[1][ix]
    lenses = np.unique([str(v.sensor) for v in views],return_inverse=True)[1][ix]
    ids = np.concatenate([v.ids for v in views])
    uv = np.concatenate([v.uv for v in views])
    keys = np.column_stack([shots,lenses,ids])
    first = np.unique(keys,axis=0,return_index=True)[1]
    R,C,K = [np.stack([getattr(v,f) for v in views]) for f in ('R','C','K')]
    return Observations(ids[first],shots[first],lenses[first],ix[first],uv[first],R,C,K)


def camera_rays(pixels, K):
    p = (np.asarray(pixels,dtype='f8')-K[...,2:])/K[...,:2]
    d = np.column_stack([p,np.ones(len(p))])
    return d/np.linalg.norm(d,axis=1,keepdims=True)


def backproject(a):
    ray = camera_rays(a.uv,a.K[a.frame])
    return np.einsum('nij,ni->nj',a.R[a.frame],ray)


def residual(a, points):
    x = np.einsum('nij,nj->ni',a.R[a.frame],points-a.C[a.frame])
    k = a.K[a.frame]
    valid = np.isfinite(x).all(1)&(x[:,2]>0)
    predictions = np.full_like(a.uv,np.nan,dtype='f8')
    predictions[valid] = x[valid,:2]/x[valid,2:]*k[valid,:2]+k[valid,2:]
    err = np.linalg.norm(predictions-a.uv,axis=1)
    return np.where(np.isfinite(err),err,np.inf)


def best_angle(directions,index,n):
    """Maximum acute angle within each *reference* track, in degrees."""
    count = np.bincount(index,minlength=n)
    start = np.cumsum(count)-count
    rays = directions[np.argsort(index,kind='stable')]
    angle = np.zeros(n)
    for m in np.unique(count[count>=2]):
        group = np.flatnonzero(count==m)
        # Blockwise work bounds intermediate storage for long tracks.
        for j in range(0,len(group),256):
            g = group[j:j+256]
            v = rays[start[g,None]+np.arange(m)]
            dot = np.einsum('nij,nkj->nik',v,v)
            best = np.abs(dot).min(axis=(1,2)).clip(0.,1.)
            angle[g] = np.degrees(np.arccos(best))
    return angle


def _sum(index, values, n):
    v = values.reshape(len(index),-1)
    z = np.stack([np.bincount(index,x,minlength=n) for x in v.T],axis=1)
    return z.reshape((n,)+values.shape[1:])


def fit_reference(refs, requested_ids, *, rounds=4, scale_px=1.):
    """Fit requested tracks without access to ANY camera in the query group.

    n_times is independent support. Degenerate solves and the optional angle
    threshold use only the other exposures. The robust method reweights ray
    least squares using only the current *reference* reprojection residuals.
    """
    ids = np.asarray(requested_ids,dtype='i8')
    if len(ids)==0 or not np.all(ids[1:]>ids[:-1]):
        raise ValueError('requested IDs must be sorted and unique')
    if scale_px<=0 or rounds<1:
        raise ValueError('positive scale and round count required')
    n = len(ids)
    take = np.isin(refs.track,ids)
    if not take.any():
        return dict(times=np.zeros(n,dtype=int), angle=np.zeros(n),
                    equal=np.full((n,3),np.nan),robust=np.full((n,3),np.nan))
    refs = refs.subset(take)
    idx = np.searchsorted(ids,refs.track)
    distinct = np.unique(np.column_stack([idx,refs.shot]),axis=0)
    times = np.bincount(distinct[:,0],minlength=n)
    rays = backproject(refs)
    angle = best_angle(rays,idx,n)
    Q = np.eye(3)[None,:,:]-np.einsum('ni,nj->nij',rays,rays)
    b = np.einsum('nij,nj->ni',Q,refs.C[refs.frame])

    def solve(weight):
        lhs = _sum(idx,Q*weight[:,None,None],n)
        rhs = _sum(idx,b*weight[:,None],n)
        eig = np.linalg.eigvalsh(lhs)
        ok = (times>=2)&(eig[:,0]>1.e-12*eig[:,-1])
        x = np.full((n,3),np.nan)
        x[ok] = np.linalg.solve(lhs[ok],rhs[ok,:,None])[:,:,0]
        return x

    equal = solve(np.ones(len(idx)))
    pred = equal
    for _ in range(rounds):
        err = residual(refs,pred[idx])
        weight = 1./(1.+(err/scale_px)**2)
        pred = solve(weight)
    return dict(times=times,angle=angle,equal=equal,robust=pred)


def fold(observations, shot):
    held = observations.shot==shot
    if not held.any():
        raise ValueError('unknown holdout exposure')
    # Remove all of this shot's frames and poses before fitting the estimator.
    ref = observations.subset(~held)
    query = observations.subset(held)
    ids,lookup = np.unique(query.track,return_inverse=True)
    result = fit_reference(ref,ids)
    out = dict(shot=query.shot,frame=observations.frame[held],track=query.track,
               times=result['times'][lookup],angle=result['angle'][lookup])
    for k in ('equal','robust'):
        x = result[k][lookup]
        valid = np.isfinite(x).all(1)
        # NaN denotes a reference-side abstention. Infinity denotes a failed
        # query prediction, and remains in the error distribution.
        out[k] = np.where(valid,residual(query,x),np.nan)
    return out


def validate(views):
    obs = collect(views)
    folds = [fold(obs,group) for group in np.unique(obs.shot)]
    return {k:np.concatenate([z[k] for z in folds]) for k in folds[0]}
