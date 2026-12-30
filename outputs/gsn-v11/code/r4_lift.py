"""Equal-view PCA and train-only surface contribution consensus in original Gaussian order."""
import os,json,time
from pathlib import Path
import torch,numpy as np
from r4_fetch import BUILD,D,fetch
os.environ.update(GSN7_TMP='/dev/shm/gsn10/general',P11_TMP=str(D),U11=str(D))
from r4_extract import SC,R,sha,plan,read,write
from u11lift import fit,proj,pull,u
rays=Path(os.getenv('R4_RAYS','/dev/shm/gsn11/root/up/rays'))
def ray(sc):
    q=next(x for x in read(R.parent/'gsn-v10/metrics/g10_rays.csv')if x['scene']==sc)
    with np.load(rays/f'{sc}.npz')as z:
        views,xy,peak=z['views'].tolist(),z['xy'],z['peak']
    assert views==plan[sc]['train'] and set(views).isdisjoint(plan[sc]['test'])
    assert sha(xy)==q['xy_sha'] and sha(peak)==q['peak_sha']
    return views,xy,peak
@torch.inference_mode()
def run(sc):
    start=time.perf_counter()
    path=D/'grids'/sc
    for _ in range(1200):
        if (path/'READY').exists():break
        time.sleep(1)
    assert (path/'READY').read_text()=='c-radio_v4-h'
    views,xy,peak=ray(sc)
    with np.load(R.parent/f'gsn-joint/models/surface_{sc}.npz')as f:
        surface=f['surface'].T
    sizes=[];native=[]
    for i in views:
        with np.load(path/f'{i}.npz')as z:
            native.append(torch.tensor(z['native'],dtype=torch.float32))
            sizes.append(z['rgb'][:2].tolist())
    assert len(native)==15 and all(len(x)==1280 for x in native)
    mean,W=fit(native)
    grids=[u(proj(x,mean,W))for x in native]
    a=pull(grids,sizes,peak,surface,xy)
    ref=json.loads((R.parent/f'gsn-v10/ply/{sc}/radio.json').read_text())
    chk=sha(a)
    assert a.shape==(ref['n'],32) and chk!=ref['feature_sha']
    np.savez(BUILD/f'models/r4basis/{sc}.npz',mean=mean.numpy(),W=W.numpy(),frames=views)
    dest=D/f'features/{sc}.bin'
    a.astype('<f4').tofile(dest.with_suffix('.partial'))
    dest.with_suffix('.partial').replace(dest)
    row=dict(scene=sc,model='C-RADIOv4-H',checkpoint=fetch.weights['v4h'][-1],frames=len(views),channels=len(mean),dimension=a.shape[1],n=len(a),nonzero=int(np.any(a,1).sum()),sha=chk,mean=sha(mean.numpy()),projection=sha(W.numpy()),geometry=ref['geometry_sha'],v3_feature_sha=ref['feature_sha'],seconds=time.perf_counter()-start)
    print(sc,a.shape,chk,row['seconds'],flush=True)
    return row
if __name__=='__main__':
    torch.set_num_threads(3)
    (D/'features').mkdir(exist_ok=True)
    (BUILD/'models/r4basis').mkdir(exist_ok=True,parents=True)
    rows=[]
    for sc in SC:
        rows.append(run(sc))
        write(BUILD/'metrics/r4_fields.csv',rows)
