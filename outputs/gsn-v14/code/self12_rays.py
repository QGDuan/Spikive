"""Regenerate physical inputs from the geometry columns and training cameras.
No old graph, masks, teacher responses, or evaluation prompt data are read.
"""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,os,hashlib,json,zipfile,zstandard
import numpy as np
from scipy.special import expit
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from dtu_scene import build, render
from export8 import receipt,read_part,unshuffle,STORE
from input5_geometry import workspace
sys.path.insert(0,str(Path(os.environ.get('GSN_PROJECT',_sp_project)).expanduser()))
from libs.colmap.colmap import read_cameras_binary,read_images_binary
ROOT=Path(__file__).resolve().parents[1]
BASE=Path(os.environ.get('SELF12_PHYSICAL','/dev/shm/gsn12/self12/physical'))
PLAN=json.loads((ROOT.parent/'gsn-features/plan.json').read_text())
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def physical(sc,ray):
    # Original RGB reconstruction. The V11 model-specific PLYs have refined positions,
    # DCs and opacities. All share the RGB point order but not identical geometry.
    with zipfile.ZipFile(ROOT.parent/'gsn-online/checkpoints/relief'/f'{sc}.zip')as z:
        n=json.loads(z.read('success.json'))['n']
        raw=zstandard.ZstdDecompressor().decompress(z.read('columns.zst'))
    g=np.frombuffer(raw,'u1').reshape(-1,4,n)
    if len(g) not in (61,110):raise ValueError('unsupported original RGB checkpoint')
    g=g[:61].transpose(2,0,1).copy().view('<f4').reshape(n,61)
    del raw
    xyz=g[:,:3].copy()
    # Geometry-only RGB refinement provides the contact graph; the earlier
    # RGB geometry provides the visibility samples. Both respect point IDs.
    ref=receipt(sc,'rgb')
    assert ref['n']==n
    refined=read_part(STORE/sc,ref,'rgb.zst')
    coords=unshuffle(zstandard.ZstdDecompressor().decompress(refined,max_output_size=n*61*4),n,61)[:,:3].copy()
    del refined
    candidate=cKDTree(coords).query(coords,k=13,workers=2)[1].astype('<u4')
    keep=candidate!=np.arange(n)[:,None]
    keep[:,-1]=keep[:,:-1].sum(1)<12
    graph=candidate[keep].reshape(n,12)
    graph.tofile(BASE/f'{sc}.adj')
    axes=Rotation.from_quat(g[:,[58,59,60,57]]).as_matrix()[:,:,:2]*np.exp(g[:,55:57].astype(float))[:,None,:]
    op=expit(g[:,54].astype(float))
    d=workspace(sc)
    cams=read_cameras_binary(d/'cameras.bin')
    frames={int(Path(im.name).stem):im for im in read_images_binary(d/'images.bin').values()}
    train=PLAN[sc]['train']
    assert len(train)==len(set(train))==15 and set(train).isdisjoint(PLAN[sc]['test'])
    def project(v):
        im=frames[v]
        cam=cams[im.camera_id]
        assert cam.model=='PINHOLE'
        params=(im.name,int(cam.width),int(cam.height),cam.params,im.qvec2rotmat(),im.tvec)
        ids,_,hits=render(ray,(xyz,axes,op),params,2,True)
        peak=np.zeros(n,'<f4')
        np.maximum.at(peak,hits['id'],hits['w'])
        sel=hits['w']==peak[hits['id']]
        pix=np.zeros(n,'<i4');pix[hits['id'][sel]]=hits['pix'][sel]
        y,x=np.divmod(pix,ids.shape[1])
        return np.stack((2*x+1,2*y+1),axis=1).astype('<u2'),peak
    with ThreadPoolExecutor(2)as pool:
        xy,peak=map(np.stack,zip(*pool.map(project,train)))
    np.savez(BASE/'rays'/f'{sc}.npz',xy=xy,peak=peak,views=np.asarray(train))
    print(sc,n,sha(graph),sha(xy),sha(peak),flush=True)
if __name__=='__main__':
    (BASE/'rays').mkdir(exist_ok=True,parents=True)
    ray=build(BASE)
    for sc in PLAN:physical(sc,ray)
