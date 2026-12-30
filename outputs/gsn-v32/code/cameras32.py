"""Independent CPU camera interface. Cameras use COLMAP pixel centers and world-to-camera R,T."""
from pathlib import Path
import json,zlib,hashlib
from PIL import Image
import numpy as np
N=Path(__file__).resolve().parents[1]
L=N/'lens'
def read(p):return json.loads(p.read_bytes())
from scipy.spatial.transform import Rotation
def centers(xs):
    r=np.array([v['R']for v in xs]).reshape(-1,3,3)
    t=np.array([v['T']for v in xs])
    return r,-(r.transpose(0,2,1)@t[:,:,None])[:,:,0]
def predict(registered,official,query):
    keys=sorted(registered)
    assert set(registered)==set(official) and not set(query)&set(registered)
    U,A=centers([official[i] for i in keys]);V,B=centers([registered[i]for i in keys])
    scale=np.median(np.linalg.norm(A-np.median(A,0),axis=1))
    omega=Rotation.from_matrix(V@U.transpose(0,2,1)).as_rotvec()
    # One local first-order position and rotation interpolation for every scene.
    # In camera coordinates, apply the average small left rotation. Interpolate center errors in world space.
    out={}
    for i,item in query.items():
        rr,cc=centers([item]);r=rr[0];c=cc[0]
        da=Rotation.from_matrix(U@r.T).magnitude()
        d2=np.sum((A-c)**2,axis=1)/scale**2+da**2
        ix=np.argsort(d2)[:8]
        w=1/np.maximum(1e-12,d2[ix]);w/=w.sum()
        R=Rotation.from_rotvec(w@omega[ix]).as_matrix()@r;C=c+w@(B-A)[ix]
        assert np.isclose(np.linalg.det(R),1.)
        out[i]=dict(R=R.ravel().tolist(),T=(-R@C).tolist(),train=[keys[k]for k in ix],weight=w.tolist())
    return out
def scale(K,base,size,origin=(0,0)):
    """Resize the complete frame, then optionally crop from (left, top)."""
    if len(base)!=2 or len(K)!=4 or len(size)!=2 or len(origin)!=2 or not np.isfinite([*K,*base,*size,*origin]).all() or min(*base,*size,*K[:2])<=0:
        raise ValueError('Need finite fx,fy,cx,cy, original and resized image size')
    if not all(0<=a<b for a,b in zip(origin,size)):raise ValueError('Invalid crop origin')
    sx,sy=np.array(size)/base
    return [float(K[0]*sx),float(K[1]*sy),float(K[2]*sx-origin[0]),float(K[3]*sy-origin[1])]
def profile(s):
    if s not in read(N/'data/calibration.json'):raise ValueError('Scene is not part of the calibrated release')
    path=L/'align'/s/'camera.json'
    if not path.is_file():raise ValueError('No publisher camera. For a raw TT image use optics32.sensor().')
    p=read(path)
    if p['camera_model']!='PINHOLE' or not p['finished'] or p['listing_source']!='images.bin':
        raise ValueError('Need final publisher PINHOLE poses')
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    if (sha(L/'official'/s/'cameras.bin')!=p['camera_sha256'] or sha(L/'official'/s/'images.bin')!=p['image_sha256']
          or sha(path.parent/'similarity.json')!=p['source_transform_sha']):
        raise ValueError('Publisher metadata changed')
    return p
def transfer(s,p,ids):
    inp=read(N/'accurate'/s/'input.json')
    if inp['scene']!=s or set(p['fit_train'])&set(ids):raise ValueError('Transfer target already a world anchor')
    train=p['fit_train']
    alone=lambda src:{i:src['cameras'][str(i)]for i in train}
    a=alone(inp);b=alone(p)
    if any(a[i]['extrinsic']!='world' or a[i]['raw_name']!=b[i]['raw_name']for i in train):
        raise ValueError('Training correspondence mismatch')
    if set(train)&set(inp['held']+inp['unused']):raise ValueError('Invalid camera split')
    return predict(a,b,{i:p['cameras'][str(i)]for i in ids})
def published(s,view,file,*,local=False):
    """Bind a released image to the intrinsics of its exact member. Refuse raw T&T and wrong scales."""
    p=profile(s);v=p['cameras'][str(view)];f=Path(file)
    if f.name!=v['raw_name']:raise ValueError('Filename differs from the published camera record')
    tag='tnt' if s in ['Train','Truck'] else 'mip'
    index=read(L/'source'/(tag+'_index.json'))
    root='tandt/'+s.lower() if tag=='tnt' else s
    raw=f.read_bytes();crc=zlib.crc32(raw)
    members=[a for k in ['images','images_2','images_4','images_8'] if (a:=root+'/'+k+'/'+f.name)in index and index[a]['crc']==crc and index[a]['bytes']==len(raw)]
    if len(members)!=1:raise ValueError('Unknown image payload. Never attach a rectified K to a raw frame')
    with Image.open(f) as im:size=list(im.size)
    W,H=p['native_size'];w,h=size
    if abs(w*H/W-h)>1.1:raise ValueError('Unexpected crop or aspect ratio')
    K=scale(p['native_K'],p['native_size'],size)
    if not np.allclose(K[2:],[w/2,h/2],atol=1e-5,rtol=0):raise ValueError('Requires off-axis projection')
    camera=dict(scene=s,view=view,member=members[0],K=K,size=size,R=v['R'],T=v['T'],extrinsic='official_sim3',source_sha=hashlib.sha256(raw).hexdigest())
    if local:
        pred=transfer(s,p,[view])[view]
        camera.update(**pred,extrinsic='train_interpolated')
    return camera
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('scene');cli.add_argument('view',type=int);cli.add_argument('file',type=Path)
    cli.add_argument('--local',action='store_true')
    a=cli.parse_args()
    print(json.dumps(published(a.scene,a.view,a.file,local=a.local),indent=1))
