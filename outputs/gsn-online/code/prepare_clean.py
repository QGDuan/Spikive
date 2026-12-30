from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from input5_geometry import workspace
from initial_views import donors,write_ply
from stage5 import OUT
def run(sc):
    assert sc in ('horse','garden')
    folder=OUT/'prepared'/sc
    source=workspace(sc)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'manifest.json').exists():return
    with np.load(OUT/f'metrics/input5_{sc}.npz')as d:tracks={k:d[k]for k in d.files}
    records=donors(source,tracks,workers=4)
    for name in ('images','images_undistorted','semantics','images.bin','cameras.bin','points3D.bin'):
        if not (folder/name).exists():(folder/name).symlink_to(source/name)
    f=folder/'points3d_with_features.ply'
    write_ply(f,records,True)
    np.savez_compressed(folder/'sources.npz',**{k:v for k,v in records.items() if k!='features'})
    obs=records['features']
    stats=dict(scene=sc,all=len(tracks['xyz']),kept=len(obs),distinct_exposures=len(np.unique(tracks['exposure'])),
        chosen_instead_of_uniform=int((obs[:,0]!=obs[:,1]).any(1).sum()),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        feature_sha256=hashlib.sha256(obs[:,1].copy().tobytes()).hexdigest(),source=str(source))
    (folder/'manifest.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':
    torch.set_num_threads(1)
    for sc in ['horse','garden']:run(sc)
