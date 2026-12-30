"""Recompute V6 surface photons and V10 visibility using only PLY columns 0:61 and RGB photos.
No feature, candidate dictionary, old stopping model or evaluation mask enters the renderer.
"""
from g10_common import *
import teacher6_surface as surf,zipfile
from scipy.spatial.transform import Rotation
from scipy.special import expit
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
def recalc(sc,fun):
    source=H.parent/'gsn-online/checkpoints/relief'/f'{sc}.zip'
    with zipfile.ZipFile(source)as z:
        cfg=json.loads(z.read('config.json'))
        raw=surf.rebuild(z)
    root=Path(cfg['workspace'])
    sys.path.insert(0,cfg['project'])
    from libs.colmap.colmap import read_cameras_binary,read_images_binary
    ply=np.frombuffer(raw,dtype='<f4',offset=raw.index(b'end_header\n')+11).reshape(-1,110).copy()
    ply[:,61:]=0
    del raw
    xyz=ply[:,:3].copy();n=len(xyz)
    axes=Rotation.from_quat(ply[:,[58,59,60,57]]).as_matrix()[:,:,:2]*np.exp(ply[:,55:57].astype(float))[:,None,:]
    opacity=expit(ply[:,54].astype(float))
    cams=read_cameras_binary(root/'cameras.bin')
    frames={int(Path(x.name).stem):x for x in read_images_binary(root/'images.bin').values()}
    def frame(v):
        fr=frames[v];cam=cams[fr.camera_id];w,h=int(cam.width),int(cam.height)
        K=cam.params;R=fr.qvec2rotmat();translation=fr.tvec
        with Image.open(root/'images_undistorted'/fr.name)as im:pixels=np.ascontiguousarray(np.asarray(im.convert('RGB'))[1::2,1::2,:])
        pos=xyz@R.T+translation
        mat=np.ascontiguousarray(np.column_stack([pos,axes[:,:,0]@R.T,axes[:,:,1]@R.T,opacity]),dtype='f8')
        order=np.argsort(pos[:,2],kind='stable').astype('i4')
        centre=np.ascontiguousarray(-translation@R,dtype='f8');stats=np.zeros(4,'f8')
        m,peak,quality=np.zeros((3,n),'f4')
        num=fun(surf.ptr(mat),surf.ptr(order),n,w,h,2,K[0],K[1],K[2]-.5,K[3]-.5,*map(surf.ptr,(ply,centre,pixels,m,peak,quality,stats)))
        assert num>=0
        val=np.sqrt((-np.expm1(-m))*peak.clip(0,1))*quality.clip(0,1)
        return np.rint(val*255).astype('u1'),np.rint(np.where(peak>.0005,peak/.1,0.)*255).clip(0,255).astype('u1')
    with ThreadPoolExecutor(2)as pool:surface,c=map(np.stack,zip(*pool.map(frame,b.plan[sc]['train'])))
    with np.load(TMP/f'net/{sc}/geo.npz')as z:
        assert np.array_equal(z['surface'],surface) and np.array_equal(c,z['c'])
    print(sc,sha(surface),sha(c),flush=True)
    return dict(scene=sc,n=n,surface_sha=sha(surface),confidence_sha=sha(c),frames=15,semantic_input=0,loaded_tokens=0,changed=0)
if __name__=='__main__':
    with tempfile.TemporaryDirectory()as td:
        fun=surf.build(td)
        rows=[recalc(sc,fun)for sc in SC]
    write(MET/'g10_surface.csv',rows)
