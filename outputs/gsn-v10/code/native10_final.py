"""Lift RADIO from 15 registered training cameras to its own final 3DGS, then apply the frozen head."""
import json,sys,tempfile,hashlib,time,shutil
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import native10_embed as e
from native10_embed import D,root
import torch
import dtu_scene
from input5_geometry import workspace
from grid7 import plan
from model7 import PROJECT
from w10geometry import primitive
sys.path.insert(0,str(PROJECT))
from libs.colmap.colmap import read_cameras_binary,read_images_binary
def rays(sc,ray,meta):
    pp=workspace(sc)
    cams=read_cameras_binary(pp/'cameras.bin')
    frames=read_images_binary(pp/'images.bin')
    views={int(Path(im.name).stem):im for im in frames.values()}
    file=root/'ply'/meta['path'];n=meta['n']
    assert e.digest(file)==meta['ply_sha'] and meta['teacher']=='radio'
    a=np.memmap(file,'<f4',mode='r',offset=meta['header'],shape=(n,110))
    assert hashlib.sha256(a[:,61:93].copy()).hexdigest()==meta['feature_sha']
    _,tan,alpha=primitive(a)
    geo=a[:,:3].copy(),tan,alpha
    train=plan[sc]['train']
    def frame(v):
        im=views[v];c=cams[im.camera_id]
        assert c.model=='PINHOLE' and im.name==plan[sc]['files'][str(v)]
        view=(im.name,int(c.width),int(c.height),c.params,im.qvec2rotmat(),im.tvec)
        with np.load(D/f'grids/{sc}/{v}.npz')as z:assert z['rgb'].tolist()==[int(c.height),int(c.width),3]
        ids,wt,hits=dtu_scene.render(ray,geo,view,2,True)
        peak=np.zeros(n,'f4');np.maximum.at(peak,hits['id'],hits['w'])
        use=hits['w']==peak[hits['id']]
        flat=np.zeros(n,'i4');flat[hits['id'][use]]=hits['pix'][use]
        y,x=np.divmod(flat,ids.shape[1]);xy=np.stack((2*x+1,2*y+1),axis=1).astype('<u2')
        assert np.all(xy<view[1:3])
        return peak,xy
    with ThreadPoolExecutor(max_workers=2)as pool:peak,xy=map(np.stack,zip(*pool.map(frame,train)))
    np.savez(D/f'rays/{sc}.npz',peak=peak,xy=xy,views=train)
    print('native rays',sc,n,flush=True)
def valid(out,meta,sc):
    if not out.is_file():return False
    cfg=json.loads(out.read_text())
    if not (cfg.get("plySha")==meta["ply_sha"] and cfg.get("featureSha")==meta["feature_sha"]
            and cfg.get('training')==list(plan[sc]['train']) and len(cfg.get("parts",[]))==1):
        return False
    asset=root/'ray'/cfg['parts'][0]
    return asset.is_file() and e.digest(asset)==cfg['sha']

def watch():
    import os
    torch.cuda.set_per_process_memory_fraction(.19)
    (D/'rays').mkdir(exist_ok=True,parents=True)
    todo=list(plan)
    with tempfile.TemporaryDirectory()as td,torch.inference_mode():
        ray=dtu_scene.build(Path(td));head=e.projection()
        for _ in range(550):
            for sc in todo.copy():
                m=root/f'ply/{sc}/radio.json'
                if not m.is_file():continue
                meta=json.loads(m.read_text())
                name='radio3d_'+sc;out=e.model/(name+'.json')
                if os.environ.get("NATIVE10_REBUILD")=="1" or not valid(out,meta,sc):
                    rays(sc,ray,meta)
                    e.quantize(sc,*e.latent(sc,head))
                    for path in [out,root/f'metrics/{name}.json']:
                        cfg=json.loads(path.read_text())
                        cfg.update(plySha=meta['ply_sha'],featureSha=meta['feature_sha'],training=plan[sc]['train'])
                        path.write_text(json.dumps(cfg))
                    torch.cuda.empty_cache()
                todo.remove(sc)
            if not todo:return
            time.sleep(5)
    raise RuntimeError(str(todo))
if __name__=='__main__':watch()
