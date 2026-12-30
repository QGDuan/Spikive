"""Measure independent, unlabeled, repeated groupings from visible 3D features.
No segmenter, annotations, prompts, prior graphs, or cache of another model are used here."""
from pathlib import Path
import sys,os,json,time,hashlib
import cv2
import numpy as np
import scipy.sparse as sp
from sklearn.cluster import ward_tree
from skimage.segmentation import slic
from input5_geometry import workspace
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1)
Z=Path(__file__).resolve().parents[1]
R=Path(os.environ['R12']);T=R/'spatial'
plan=json.loads((Z.parent/'gsn-features/plan.json').read_text())
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def readcloud(sc,t):
    info=json.loads((Z/f'ply/{sc}/{t}.json').read_text())
    a=np.memmap(Z/f'ply/{sc}/{t}.ply',dtype='<f4',offset=info['header'],mode='r',shape=(info['n'],110))
    f=a[:,61:93].copy()
    assert sha(f)==info['feature_sha'] and sha(a[:,:61])==info['geometry_sha']
    return f,a
def norm(x):
    a=x-x.mean(0);return a/np.sqrt(max(np.square(a).sum()/len(a),1e-10))
def tree(F,adj):
    m=len(F)
    pairs,k,_,_,dist=ward_tree(F,connectivity=adj,return_distance=True)
    assert k==1
    # Lifespan under Ward merging, with all cuts shared across inputs.
    death=np.ones(2*m-1);birth=np.r_[np.full(m,m),np.arange(m-1,0,-1)]
    death[pairs]=np.arange(m,1,-1)[:,None]
    life=np.log(birth/death)
    out=[]
    for cut in (256,128,64,32,16,8):
        owner=np.arange(2*m-1)
        for u in range(m-cut-1,-1,-1):
            a,b=pairs[u];owner[a]=owner[b]=owner[m+u]
        out.append(owner[:m])
    return np.array(out,dtype='u2'),life.astype('f4')
def work(arg):
    sc,teachers=arg
    dest=T/sc;dest.mkdir(exist_ok=True,parents=True)
    with np.load(R/f'eval/rays/{sc}.npz')as z:
        xy,peak,views=z['xy'],z['peak'],z['views'].tolist()
    assert views==plan[sc]['train'] and set(views).isdisjoint(plan[sc]['test'])
    fields={t:readcloud(sc,t)[0] for t in teachers}
    for ix,v in enumerate(views):
        path=dest/f'{v}.npz'
        if path.exists():continue
        tic=time.monotonic()
        with Image.open(workspace(sc)/'images_undistorted'/plan[sc]['files'][str(v)])as im:
            rgb=np.asarray(im.convert('RGB'))
        H,W=rgb.shape[:2]
        h,w=np.rint(np.array([H,W])*(256./max(H,W))).astype(int)
        image=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
        parcel=slic(image,n_segments=3072,compactness=14,start_label=0,max_num_iter=5)
        m=parcel.max()+1
        assert 256<m<32768
        ind=parcel.ravel()
        lab=cv2.cvtColor(image.astype('f4')/255,cv2.COLOR_RGB2Lab)
        avg=sp.csr_matrix((np.ones(h*w,'f4'),(ind,np.arange(h*w))),shape=(m,h*w))
        C=norm((avg@lab.reshape(-1,3))/np.bincount(ind)[:,None])
        a=np.r_[parcel[1:].ravel(),parcel[:,1:].ravel()]
        b=np.r_[parcel[:-1].ravel(),parcel[:,:-1].ravel()]
        adj=sp.csr_matrix((np.ones(len(a),'f4'),(a,b)),shape=(m,m));adj=adj+adj.T
        x,y=xy[ix].T
        group=parcel[np.minimum(h-1,(y.astype('f4')*h/H).astype(int)),np.minimum(w-1,(x.astype('f4')*w/W).astype(int))]
        ids=np.flatnonzero(peak[ix]>0)
        weights=peak[ix,ids].clip(0,1)**.5
        M=sp.csr_matrix((weights,(group[ids],ids)),shape=(m,len(group)))
        mass=M.sum(1).A
        data={'xy':parcel.astype('u2'),'shape':[H,W],'view':v}
        for t,f in fields.items():
            A=M@f
            B=A/np.maximum(mass,1.e-10)
            B[mass[:,0]<=0]=(adj@B)[mass[:,0]<=0]
            B/=np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1.e-10)
            x=norm(B)
            assert np.isfinite(x).all()
            for k,X in [('',np.column_stack((x,.6*C)))]:
                cuts,life=tree(X,adj);data[t+k]=cuts;data[t+k+'_life']=life
        with path.with_suffix('.part').open('wb') as file:np.savez(file,**data)
        path.with_suffix('.part').replace(path)
        print(sc,v,m,round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=7) as p:
        list(p.map(work,[(sc,sys.argv[1:] or ['dinov3','radio','sam1','sam2'])for sc in plan]))
