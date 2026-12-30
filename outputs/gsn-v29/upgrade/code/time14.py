"""Isolated W14 baseline. Use precision-preserving historical five time + four terminal coefficients."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import os,sys,json,hashlib,concurrent.futures
import numpy as np
from scipy.spatial import cKDTree
U=Path(__file__).resolve().parents[1];Z=U.parent;B=U/'w14'
T=Z.parent/'gsn-v14/code';sys.path.insert(0,str(T))
import time12 as t,fit_terminal14 as e
for mod in t,e:
    mod.ROOT=B;mod.PLY=B/'ply';mod.ADJ=B/'eval';mod.DEST=B/'models/time12'
e.target=B/'models/end14'
for f in (t.PLY,t.ADJ,t.DEST,e.target,B/'metrics'):f.mkdir(exist_ok=True,parents=True)
def run(s):
    original=Path((_sp_data + '/gsn-v26/sam2'))/s[2:]/'sam2.ply'
    info=json.loads(original.with_suffix('.json').read_bytes());n=info['n']
    assert info['teacher']=='sam2'and info['ply_sha']==hashlib.sha256(original.read_bytes()).hexdigest()
    a=np.memmap(original,mode='r',dtype='<f4',offset=info['header'],shape=(n,110))
    assert t.digest(a[:,61:93])==info['feature_sha']
    cloud=t.PLY/s/'sam2.ply';cloud.parent.mkdir(exist_ok=True)
    if not cloud.is_symlink():cloud.symlink_to(original)
    assert cloud.samefile(original)
    info.update(scene=s,geometry_sha=t.digest(a[:,:61]),path=s+'/sam2.ply',bytes=original.stat().st_size)
    cloud.with_suffix('.json').write_text(json.dumps(info,indent=1)+'\n')
    coords=a[:,:3].copy()
    candidate=cKDTree(coords).query(coords,k=13,workers=1)[1].astype('<u4')
    keep=candidate!=np.arange(n)[:,None]
    keep[:,-1]=keep[:,:-1].sum(1)<12
    graph=candidate[keep].reshape(n,12)
    graph.tofile(t.ADJ/f'{s}.adj')
    meta=t.run((s,'sam2',min(n,65536),True))
    stats=e.train14((s,'sam2'))
    return dict(leak=meta,terminal=stats)
if __name__=='__main__':
    scenes=list(json.loads((Z/'extended/metrics/maps.json').read_bytes()))
    with concurrent.futures.ProcessPoolExecutor(3)as pool:
        results=list(pool.map(run,scenes))
    (B/'metrics/retrain_time.json').write_text(json.dumps(results,indent=1,allow_nan=False)+'\n')
