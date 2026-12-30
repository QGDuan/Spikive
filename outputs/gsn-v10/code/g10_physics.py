"""Generate all 120 training photon anchors from PLY geometry and camera parameters only.

When the legacy archive contains a separate feature stream it is never opened. Equality with
the previous replay is verified by the SHA-256 of every (u,v) and contribution array.
"""
from g10_common import *
from transport7 import workspace,ob
from scipy.special import expit
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor
import zstandard as zstd, zipfile

def columns(sc):
    with zipfile.ZipFile(H.parent/'gsn-online/checkpoints/relief'/f'{sc}.zip') as z:
        config=json.loads(z.read('config.json'))
        n=json.loads(z.read('success.json'))['n']
        raw=zstd.ZstdDecompressor().decompress(z.read('columns.zst'))
    x=np.frombuffer(raw,'u1').reshape(-1,4,n)
    assert len(x) in (61,110)
    return config,x[:61].transpose(2,0,1).copy().view('<f4').reshape(n,61)

def collect(sc,ray):
    cfg,g=columns(sc)
    n=len(g)
    sys.path.insert(0,str(cfg['project']))
    from libs.colmap.colmap import read_cameras_binary,read_images_binary
    root=workspace(sc);cams=read_cameras_binary(root/'cameras.bin')
    frames={int(Path(im.name).stem):im for im in read_images_binary(root/'images.bin').values()}
    xyz=g[:,:3].copy()
    axes=Rotation.from_quat(g[:,[58,59,60,57]]).as_matrix()[:,:,:2]*np.exp(g[:,55:57].astype(float))[:,None,:]
    opacity=expit(g[:,54].astype(float))
    train=b.plan[sc]['train'];assert len(train)==15 and set(train).isdisjoint(b.plan[sc]['test'])
    def sample(v):
        im=frames[v];cam=cams[im.camera_id];assert cam.model=='PINHOLE'
        params=(im.name,int(cam.width),int(cam.height),cam.params,im.qvec2rotmat(),im.tvec)
        ids,_,hits=ob.render(ray,(xyz,axes,opacity),params,2,True)
        peak=np.zeros(n,'<f4');np.maximum.at(peak,hits['id'],hits['w'])
        sel=hits['w']==peak[hits['id']]
        pix=np.zeros(n,'<i4');pix[hits['id'][sel]]=hits['pix'][sel]
        y,x=np.divmod(pix,ids.shape[1])
        return np.stack((2*x+1,2*y+1),axis=1).astype('<u2'),peak
    with ThreadPoolExecutor(2)as pool:xy,peak=map(np.stack,zip(*pool.map(sample,train)))
    return xy,peak

def main():
    previous=MET/'g10_rays.csv'
    refs={r['scene']:r for r in read(previous)} if previous.exists()else {}
    rows=[]
    with tempfile.TemporaryDirectory()as td:
        ray=ob.build(Path(td))
        for sc in SC:
            xy,peak=collect(sc,ray)
            if sc in refs:
                assert sha(xy)==refs[sc]['xy_sha'] and sha(peak)==refs[sc]['peak_sha']
            p=TMP/f'rays/{sc}.npz'
            if not p.exists():
                save_npz(p,xy=xy,peak=peak,views=np.array(b.plan[sc]['train']))
            else:
                with np.load(p)as data:
                    assert np.array_equal(data['xy'],xy) and np.array_equal(data['peak'],peak)
            rows.append(dict(scene=sc,views=15,n=peak.shape[1],xy_sha=sha(xy),peak_sha=sha(peak),
                             semantic_columns=0,lookup_tables=0,verified=sc in refs))
            write(MET/'g10_physics.csv',rows)
            print(sc,rows[-1]['peak_sha'],flush=True)
if __name__=='__main__':main()
