from pathlib import Path
import os,sys,numpy as np,hashlib,csv,json,re
from types import SimpleNamespace
from PIL import Image
Z=Path(__file__).resolve().parents[1]; OUT=Z.parent; P=OUT.parent
A=OUT/"gsn-v17";X=OUT/"gsn-v16";U=OUT/"gsn-v15"; RAM=Path("/dev/shm/gsn18"); LIVE=RAM/"ply"
V=OUT/'gsn-v14';RUN=P/'work/interactive';T=OUT/'gsn-v10'
R=Path(os.environ['R'])
SCENES='scan97 scan24 room bonsai lounge horse garden truck'.split()
FIELDS='sam1 sam2 dinov3 radio'.split()
sys.path.insert(0,str(RUN/'corrected'))
from libs.colmap.colmap import read_cameras_binary,read_images_binary
def sha(a):
    if isinstance(a,np.ndarray):a=np.ascontiguousarray(a)
    return hashlib.sha256(a).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def dump(p,rows):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.with_suffix('.writing').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    p.with_suffix('.writing').replace(p)
def job(sc,t):return sc+'_'+t
def meta(p):return json.loads(p.with_suffix('.json').read_text())
def ply(p):
    a=meta(p)
    with p.open('rb')as f:h=f.read(a['header'])
    x=np.memmap(p,dtype='<f4',offset=len(h),mode='r',shape=(a['n'],110))
    assert sha(x[:,61:93])==a['feature_sha'] and sha(x[:,:61])==a['geometry_sha']
    return h,x
def save(dst,sc,t,h,x,parent=None,more={}):
    n=len(x)
    assert x.shape==(n,110) and x.dtype==np.float32 and np.isfinite(x).all()
    h=re.sub(b'element vertex [0-9]+',b'element vertex '+str(n).encode(),h)
    dst=dst/sc;dst.mkdir(exist_ok=True,parents=True)
    p=dst/(t+'.ply')
    with p.with_suffix('.writing').open('wb') as f:f.write(h);x.tofile(f)
    p.with_suffix('.writing').replace(p)
    dig=hashlib.sha256(h);dig.update(x)
    m=dict(scene=sc,teacher=t,n=n,header=len(h),bytes=p.stat().st_size,geometry_sha=sha(x[:,:61]),feature_sha=sha(x[:,61:93]),ply_sha=dig.hexdigest(),path=sc+'/'+t+'.ply',**more)
    if parent is not None:
        np.save(p.with_suffix('.parent.npy'),parent);m['parent_sha']=sha(parent)
    p.with_suffix('.write').write_text(json.dumps(m,indent=1));p.with_suffix('.write').replace(p.with_suffix('.json'))
    return m
def cameras(sc):
    root={'scan97':RUN/'rbf/long/recovered/scan97','scan24':RUN/'adaptive/resume24'}.get(sc,RUN/'scenes'/sc/'scene')
    allphotos={int(r['view']):r for r in read(T/'metrics/r10_photos.csv')if r['scene']==sc}
    train=sorted(v for v,r in allphotos.items()if r['hold']=='0')
    held=sorted(set(allphotos)-set(train)); teachers=sorted(v for v in train if allphotos[v]['teacher']=='1')
    assert len(teachers)==15 and not set(held)&set(teachers)
    cams=read_cameras_binary(root/'cameras.bin');poses=read_images_binary(root/'images.bin')
    inputs={}
    for im in poses.values():
        i=int(Path(im.name).stem)
        if i not in allphotos:continue
        c=cams[im.camera_id];assert c.model=='PINHOLE'
        assert max(abs(c.params[2]-.5*c.width),abs(c.params[3]-.5*c.height))<1e-5
        inputs[i]=(im.name,int(c.width),int(c.height),c.params,im.qvec2rotmat(),im.tvec)
    assert inputs.keys()==allphotos.keys()
    return root,inputs,train,held,teachers,allphotos
