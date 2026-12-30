"""CPU diagnosis of the *color* SH design at the 30k scan24 initialization.

These are angular conditioning bounds. Camera rows ignore occlusions unless
explicitly masked by historical peak samples. They are not SH synapse scores.
"""
import sys
import json
from pathlib import Path
import numpy as np
from plyfile import PlyData

from resume24 import OUT, BASE, RUN, MODEL, SOURCE, TRAIN, EVAL

sys.path[:0]=[str(RUN/'corrected'),str(RUN/'corrected/libs')]
from libs.colmap.colmap import read_images_binary
from utils.math import eval_sh


def diagnose():
    images=read_images_binary(SOURCE/'images.bin')
    centers={int(Path(m.name).stem):-m.qvec2rotmat().T@m.tvec for m in images.values()}
    all_poses=sorted(set(centers)-set(EVAL))
    assert len(all_poses)==47 and set(TRAIN)<=set(all_poses)
    v=PlyData.read(MODEL)['vertex'].data
    xyz=np.stack([v[k] for k in 'xyz'],1)
    xy=np.random.default_rng(2415).choice(len(v),4096,replace=False)
    peak=[]
    for view in TRAIN:
        with np.load(BASE/f'work/stop/obs/fr{view}.npz') as cache:
            peak.append(cache['peak'])
    peak=np.stack(peak,axis=1)
    assert peak.shape==(len(v),len(TRAIN))
    assert np.isfinite(peak).all()
    support=(peak>0).sum(1)
    strong=(peak>.1).sum(1)
    def profile(ids,visible=False):
        ray=xyz[xy,None,:].astype('f8')-np.array([centers[i] for i in ids])[None,:,:]
        ray/=np.linalg.norm(ray,axis=2,keepdims=True)
        basis=eval_sh(3,np.eye(16),ray)
        assert basis.shape==(4096,len(ids),16)
        if visible:basis*=(peak[xy,:,None]>0)
        s=np.linalg.svd(basis,compute_uv=False)
        s=np.pad(s,((0,0),(0,16-s.shape[-1])))
        idx=np.maximum(s[:,0:1],1.e-12)
        rank=(s>idx*1.e-10).sum(1)
        strong_rank=(s>idx*.01).sum(1)
        return dict(views=len(ids),sampled_visibility=visible,median_rank=float(np.median(rank)),
                    full_rank_fraction=float((rank==16).mean()),
                    median_smin_over_smax=float(np.median(s[:,-1]/idx[:,0])),
                    median_above_one_percent=float(np.median(strong_rank)))
    d=dict(n=len(v),sample_size=len(xy),seed=2415,colors_per_channel=16,
           median_support=float(np.median(support)),fraction_support_lt_4=float((support<4).mean()),
           median_peaks_gt_01=float(np.median(strong)),fraction_peaks_gt_01_lt_4=float((strong<4).mean()),
           train_ideal=profile(TRAIN),train_sampled=profile(TRAIN,True),augmented_ideal=profile(all_poses))
    p=OUT/'metrics/semantic_scan24_sh.json'
    p.write_text(json.dumps(d,indent=2))
    print(p.read_text())
    return d

if __name__=='__main__':diagnose()
