"""Distortion cross-check with descriptor correspondences re-matched without intrinsics filters."""
from pathlib import Path
import sys,json,os,time,numpy as np
L=Path(__file__).resolve().parent;N=L.parent;sys.path.insert(0,str(N/'data'))
from register32 import Scene,Solver,readfeature,unit,cv2
from scipy.spatial.transform import Rotation
cal=json.loads((N/'data/calibration.json').read_bytes())
def pairs(s):
    file=L/(s+'.npz')
    if file.exists():return
    t=time.monotonic();a=Scene(s);sol=Solver(a);names=cal[s]['train']
    info=json.loads((a.path/'camera_final.json').read_bytes())['cameras']
    # Same old training-only image list. No test rays or RGB used.
    numbers=sorted(names,key=lambda i:a.names.index(names[i]))
    assert not set(a.protect)&set(names.values())
    def pose(i):
        if int(i)>=10000:
            v=info[i];return np.array(v['R']).reshape(3,3),np.array(v['T'])
        _,q,t,_=a.images[names[i]]
        return Rotation.from_quat(np.roll(q,-1)).as_matrix(),t
    by={}
    def lookup(i):
        if i not in by:
            n=names[i];conn,idx=(sol.c1,a.dbnames[n])if n in a.dbnames else (sol.c2,sol.extra[n])
            by[i]=readfeature(conn,idx,'keypoints')[:,:2].astype('f8'),unit(readfeature(conn,idx,'descriptors').astype('f4')).astype('f4')
        return by[i]
    rng=np.random.default_rng(3302)
    m,w,h,f,cx,cy,k=cal[s]['native'];rows=[]
    # Spread anchors across the temporal trajectory. Multiple baseline lengths identify radial effects.
    for ii in np.linspace(0,len(numbers)-6,44,dtype=int):
        i=numbers[ii];u,d=lookup(i)
        cv2.setRNGSeed(int(ii)+131);tree=cv2.flann_Index(d,dict(algorithm=1,trees=4))
        for jump in (3,8,15,1):
            if ii+jump>=len(numbers):continue
            j=numbers[ii+jump]
            q,e=lookup(j);idx,dist=tree.knnSearch(e,2,params={'checks':48})
            good=np.flatnonzero((dist[:,0]<.69**2*dist[:,1])&(dist[:,0]<.68**2))
            good=good[np.argsort(dist[good,0])];good=good[np.unique(idx[good,0],return_index=True)[1]]
            # No epipolar, reprojection or depth gate here.
            if len(good)<66:continue
            left=u[idx[good,0]];right=q[good]
            both=np.concatenate((left,right),1)
            _,uni=np.unique((left/2).astype(int),axis=0,return_index=True);both=both[uni]
            if len(both)<60:continue
            ri,ti=pose(i);rj,tj=pose(j);r=rj@ri.T;delta=tj-r@ti
            if np.linalg.norm(delta)<1.e-6:continue
            trans=delta/np.linalg.norm(delta)
            both=both[rng.permutation(len(both))[:300]]
            rows.append((int(i),int(j),r,trans,both))
            if jump>3 or len(both)>160:break
        tree.release()
    if not len(rows):raise RuntimeError(s)
    # Stratification by pair, separation within every pair prior to any fitting.
    cap=max(len(x[-1]) for x in rows)
    points=np.zeros((len(rows),cap,4));valid=np.zeros((len(rows),cap),bool)
    for k0,x in enumerate(rows):
        points[k0,:len(x[-1])]=x[-1];valid[k0,:len(x[-1])]=True
    np.savez(file,i=[v[0]for v in rows],j=[v[1]for v in rows],R=[v[2]for v in rows],
       T=[v[3]for v in rows],points=points,valid=valid,model=[w,h,f,cx,cy,k])
    print(s,len(rows),valid.sum(),round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':
    cv2.setNumThreads(1)
    for s in sys.argv[1:]or list(cal):pairs(s)

