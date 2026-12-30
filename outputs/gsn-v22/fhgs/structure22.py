"""Offline independent check of unfiltered, local-compositing moments on saved PLYs."""
from pathlib import Path
import numpy as np
import argparse
from archive22 import J,SCENES,FIELDS,MODES,original,load
from data15 import dump,sha

def frames(q):
    q=q.astype('f8')
    a,x,y,z=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    return np.stack([1-2*(y*y+z*z),2*(x*y+a*z),2*(x*z-a*y),
                     2*(x*y-a*z),1-2*(x*x+z*z),2*(y*z+a*x),
                     2*(x*z+a*y),2*(y*z-a*x),1-2*(x*x+y*y)],1).reshape(-1,3,3)

def infer(x,y,uid):
    n=len(x)
    ids=uid[n:]
    scales=np.exp(y[ids,55:57].astype('f8'))
    assert np.array_equal(y[ids,55:57],y[n:,55:57])
    rotation=frames(x[ids,57:61])
    delta=y[n:,:3].astype('f8')-y[ids,:3]
    sm=np.einsum('nij,nj->ni',rotation,delta)
    axis=np.argmax(np.abs(sm[:,:2]),axis=1)
    assert np.all(sm[np.arange(len(ids)),axis]>0)
    return ids,axis,sm[:,:2]/scales

def inspect(x,y,uid):
    n=len(x)
    ids,axis,sep=infer(x,y,uid)
    sa=np.exp(x[:,55:57].astype('f8'))
    sb=np.exp(y[:n,55:57].astype('f8'))
    area=sb.prod(1)/sa.prod(1)
    sigmoid=lambda z:1./(1.+np.exp(-z.astype('f8')))
    a=sigmoid(x[:,54])
    l,r=sigmoid(y[ids,54]),sigmoid(y[n:,54])
    assert (a[ids]<.5).all() and (r>2/255.).all()
    # For identical covariance kernels the product integrates to half the area
    # times exp(-||delta||²/4); its centroid is the mean of their centres.
    q=.5*l*r*np.exp(-.25*(sep**2).sum(1))
    joint=l+r-q
    ratio=area.copy()
    ratio[ids]*=joint/a[ids]
    relative=np.abs(ratio-1)
    center=y[:n,:3].astype('f8')
    center[ids]+=((r-.5*q)/joint)[:,None]*(y[n:,:3].astype('f8')-center[ids])
    tangent=np.einsum('nij,nj->ni',frames(x[:,57:61]),center-x[:,:3])
    offset=tangent[:,:2]/sa
    normal=np.abs(tangent[:,2])/sa.max(1)
    # Continuous covariance recovered directly from the doublet, no optimizer state.
    f=(r-.5*q)/joint
    u=sep*f[:,None]
    moment=((l+r-.5*q)/joint)[:,None]+((r-.25*q)/joint)[:,None]*sep**2-u**2
    stretch=sb/sa
    stretch[ids]*=np.sqrt(moment)
    assert (stretch>0).all()
    det=stretch.prod(1)
    # A geometric bound is confirmed on the actual rounded files to finite accuracy.
    # Report worst values directly. Do not discard rows near the floating-point floor.
    rgb=abs((y[:,6:9]-x[:,6:9][uid])*.28209479177387814)
    excess=np.maximum(0,np.abs(tangent[:,:2])-sa/64.).max(1)
    ulps=np.linalg.norm(np.spacing(y[:n,:3]).astype('f8'),axis=1)
    return dict(nominal_excess=int((excess>0).sum()),split_excess=int((excess[ids]>0).sum()),
        max_world_excess=float(excess.max()),more_than_one_ulp_norm=int((excess>ulps).sum()),
        uid=n,rows=len(y),splits=len(ids),axis0=int((axis==0).sum()),axis_sha=sha(axis.astype('u1')),
        opacity_child_min=float(r.min()),max_separation_error=float(np.abs(np.linalg.norm(sep,axis=1)-.5).max()),
        max_local_mass_error=float(relative.max()),mean_local_mass_error=float(relative.mean()),
        max_det_error=float(np.abs(det-1).max()),max_log_scale=float(np.abs(np.log(stretch)).max()),
        mean_offset=float(np.linalg.norm(offset,axis=1).mean()),
        max_offset_per_axis=float(np.abs(offset).max()),max_normal=float(normal.max()),
        max_rgb=float(rgb.max()),mean_rgb=float(rgb.mean()),
        changed_centroids=int(np.any(center!=x[:,:3],axis=1).sum()),
        changed_dc=int(np.any(rgb>0,axis=1).sum()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=MODES)
    m=p.parse_args().mode
    rows=[]
    for s,t in ([(s,t) for s in SCENES for t in FIELDS] if m=='BoundShort' else [('scan97','sam1')]):
        base=original(s,t)
        _,y,ix,_,info=load(s,t,m,base)
        values=inspect(base[1],y,ix)
        print(s,t,values['splits'],values['max_local_mass_error'],values['max_normal'],values['max_offset_per_axis'],flush=True)
        rows.append(dict(scene=s,teacher=t,arm=m,field=info['ply_sha'],**values))
        del y,base
    dump(J/'measure'/m/'structure.csv',rows)
