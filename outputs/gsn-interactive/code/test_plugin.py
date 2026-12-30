from pathlib import Path
from types import SimpleNamespace
import numpy as np
from core.viewer.gsn_plugin import GSNViewer,Snapshot
root=Path(__file__).resolve().parents[1]/'models'
for scale,n in enumerate([4589,8938,13762]):
    a=Snapshot(root/'scan97.npz','bank',scale)
    assert len(a.decode(20308))==n
for name,seed,mode,n in [('scan24',13343,'gsn',878),('scan97',20308,'bank',8938),('truck',1115,'pulse',306)]:
    v=GSNViewer.from_config(dict(enabled=False,gsn_mode=mode,gsn_snapshot=root/(name+'.npz')))
    point=v.decoder.xyz[seed]
    v._last_payload=SimpleNamespace(indices=np.array([seed]),centers=point.copy()[None])
    e=SimpleNamespace(ray_origin=point-np.array([0,0,1]),ray_direction=[0,0,1])
    v._handle_scene_click(e)
    print(name,mode,len(v.selection.selected_indices))
    assert v.selection.selected_indices[0]==seed and len(v.selection.selected_indices)==n
    v._last_payload.centers+=1
    v._handle_scene_click(e)
    assert not v.selection.selected_indices
print('PASS: seed, full-graph selection, candidate scales and stale snapshot rejection')
