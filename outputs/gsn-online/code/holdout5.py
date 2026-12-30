"""Controlled appearance test, independent of the standard segmentation runs."""
from stage5 import TMP,OUT
from train_extended import RUN,config,make_trainer,OUT as V4
import hashlib,os,sys,json,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(OUT/'addon'))
from fhgs_online import install
from initial_views import donors,write_ply
from input5_geometry import buffers
from perf5 import save
M=OUT/'metrics'
held={'horse':[53,60,68,73,80,87],'garden':[15,22,31,36,44,49]}
def sha(x):return hashlib.sha256(x).hexdigest()
def job(sc,arm,steps=2000):
    file=M/f'holdout_{arm}_{sc}.csv'
    if file.is_file():return
    c=config(RUN/f'scenes/{sc}/config.json');c['project']=RUN/'corrected'
    sys.path[:0]=[str(c['project']),str(c['project']/'libs')]
    from core.renderer import render
    from utils import ssim
    views=json.loads((V4.parent/'gsn-lab/tokens/manifest.json').read_text())[sc]['views']
    out=[f'{x:04d}'for x in held[sc]]
    assert not set(held[sc])&set(views)
    src=c['workspace']
    tracks=buffers(sc,withheld=out)
    assert len(tracks['names'])==33 and not set(tracks['names'])&set(out)
    records=donors(src,tracks)
    assert not set(records['view'].ravel())&set(out)
    if arm=='U':
        np.savez_compressed(M/f'holdout_donors_{sc}.npz',**{k:v for k,v in records.items() if k not in ('features',)})
    with tempfile.TemporaryDirectory(dir=TMP) as temp:
        path=Path(temp);f=path/'prepared';f.mkdir()
        c['workspace']=f
        for name in ('images','images_undistorted','semantics','images.bin','cameras.bin','points3D.bin'):
            (f/name).symlink_to(src/name)
        ply=f/'points3d_with_features.ply'
        write_ply(ply,records,arm=='M')
        for v in views:(path/f'grid{v:04d}.npz').symlink_to(RUN/f'lab/{sc}/grid{v}.npz')
        tr=make_trainer(c,path,steps,prepared=True)
        tr.save_iterations=[];tr.test_iterations=[]
        tr.memory_policy.release_camera_cache_after_iter=False
        init=tr.gaussians.get_semantic.detach().cpu().numpy()
        assert np.array_equal(init,records['features'][:,int(arm=='M')])
        binding=install(tr,f,path,[f'{v:04d}'for v in views],path/'online',
                        probes=128,threads=4,keyframes=arm!='U',withheld=out)
        every=[];base=tr.loss_computer
        def log(pkg,cam,it):
            assert cam.image_name not in out
            every.append(cam.image_name)
            return base(pkg,cam,it)
        tr.loss_computer=log
        try:
            tr.run()
            binding.save()
            assert len(every)==steps and not set(every)&set(out)
            meta=json.loads((path/'online/training.json').read_text())
            assert meta['online']['exact_inheritance'] and not set(meta['cameras']['counts'])&set(out)
            scene_meta=dict(scene=sc,arm=arm,steps=steps,init=len(init),changed_donors=int(np.any(records['features'][:,0]!=records['features'][:,1],axis=1).sum()),
                gs=meta['online']['n'],init_sha=sha(ply.read_bytes()),order_sha=sha(','.join(every).encode()),exact=True)
            meta['inputs']=scene_meta
            (OUT/f'models/holdout_{arm}_{sc}.json').write_text(json.dumps(meta,indent=2))
            (OUT/f'models/holdout_{arm}_{sc}.bin').write_bytes((path/'online/online.bin').read_bytes())
            cameras={cam.image_name:cam for cam in tr.cameras.ready_cameras('train')}
            rows=[]
            with torch.no_grad():
                for name in out:
                    camera=cameras[name];pkg=render(camera,tr.gaussians,tr.pipe,tr.background)
                    image=pkg['render'].clamp(0,1);gt=camera.gt_image_cuda().clamp(0,1)
                    A=pkg['rend_alpha'];E=pkg['rend_fgt_dist']
                    rows.append(dict(**scene_meta,view=name,psnr=float(-10*torch.log10((image-gt).square().mean())),ssim=float(ssim(image,gt)),
                                coverage=float((A>=.5).float().mean()),mass=float(A.mean()),cost=float(E.sum()/A.sum())))
                    camera.release_gpu_cache()
            save(file,rows)
            print('verified',sc,arm,scene_meta,flush=True)
        finally:tr.cleanup()
if __name__=='__main__':job(*sys.argv[1:])
