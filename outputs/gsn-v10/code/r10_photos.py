"""Camera intrinsics and duplicate exposure audit for both historical protocols."""
import sys
from pathlib import Path
from PIL import Image
import numpy as np
from r10_pack import ROOT,SCENES,base
from teacher6 import Teacher6
from input5_geometry import workspace
from grid7 import plan
sys.path.insert(0,str(Teacher6('horse').cfg['project']))
from libs.colmap.colmap import read_cameras_binary,read_images_binary
def check():
    history=base.read_csv(ROOT/'metrics/r10_provenance.csv')
    photos=[];report=[]
    for sc in SCENES:
        hints={int(q['view']):q for q in history if q['scene']==sc}
        where=workspace(sc)
        assert Path(Teacher6(sc).cfg['workspace']).resolve()==where.resolve()
        cameras=read_cameras_binary(where/'cameras.bin')
        images=read_images_binary(where/'images.bin')
        entries=[]
        for x in images.values():
            path=where/'images_undistorted'/x.name
            if not path.is_file():continue
            i=int(Path(x.name).stem)
            hint=hints[i];camera=cameras[x.camera_id]
            assert camera.model=='PINHOLE'
            fx,fy,cx,cy=camera.params
            with Image.open(path)as im:rgb=np.array(im.convert('RGB'),dtype='u1')
            h,w=rgb.shape[:2]
            assert camera.width==w and camera.height==h
            entries.append(dict(scene=sc,view=i,w=w,h=h,fx=fx,fy=fy,cx_offset=cx-.5*w,cy_offset=cy-.5*h,
                                sha=base.sha(rgb),prior=int(hint['v5_visits']),hold=int(hint['v10_hold']),
                                cold_hold=int(hint['v6_cold_hold']),cold_train=int(hint['v6_cold_train']),
                                teacher=int(i in plan[sc]['train'])))
        assert len(entries)==len(hints)
        old={q['sha']for q in entries if q['prior']>0}
        fit={q['sha']for q in entries if not q['hold']}
        held={q['sha']for q in entries if q['hold']}
        cold={q['sha']for q in entries if q['cold_train']}
        novel={q['sha']for q in entries if q['cold_hold']}
        gap=lambda k:max(abs(q[k])for q in entries)
        report.append(dict(scene=sc,n=len(entries),unique_rgb=len(set(q['sha']for q in entries)),shapes=len(set((q['h'],q['w'])for q in entries)),
               max_cx_error=gap('cx_offset'),max_cy_error=gap('cy_offset'),duplicates=len(fit&held),cold_duplicates=len(novel&cold),
               prior_seen=len(old&held),prior_unseen=len(held-old)))
        photos+=entries
    base.write_csv(ROOT/'metrics/r10_photos.csv',photos)
    base.write_csv(ROOT/'metrics/r10_camera_check.csv',report)
    print(len(photos),'registered',sum(q['duplicates']for q in report),'duplicates',sum(q['cold_duplicates']for q in report),'cold duplicates')
if __name__=='__main__':check()
