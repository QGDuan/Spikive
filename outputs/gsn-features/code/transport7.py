"""Recompute only the selected training camera donors, independent of which teacher is evaluated."""
from model7 import *
from concurrent.futures import ThreadPoolExecutor
from teacher6 import Teacher6
from stage5 import SCENES
from input5_geometry import workspace
from click5 import vertices,graph_files
from dtu_scene import inputs
from archive5 import rebuild
import zipfile,tempfile,observations as ob
from table6 import write
V6=ROOT.parent/'gsn-joint'
def compute(sc,path,ray):
 t=Teacher6(sc);meta=json.loads((V6/f'models/surface_{sc}.json').read_text())
 assert meta['views']==t.views and not set(t.views)&set(t.meta['eval_views'])
 c=dict(t.cfg,workspace=workspace(sc),project=Path(t.cfg['project']),model=str(path/'source.ply'))
 with zipfile.ZipFile(t.path)as z:(path/'source.ply').write_bytes(rebuild(z))
 scene,old,views=inputs(c);cams={int(Path(v[0]).stem):v for v in views}
 assert hashlib.sha256(old).hexdigest()==meta['semantics']
 n=len(old);surf=np.load(V6/f'models/surface_{sc}.npz')['surface']
 def frame(v):
  ids,wt,hits=ob.render(ray,scene,cams[v],2,True)
  strength=np.zeros(n,'f4');np.maximum.at(strength,hits['id'],hits['w'])
  use=(hits['w']==strength[hits['id']])
  pix=np.zeros(n,'i4')
  pix[hits['id'][use]]=hits['pix'][use]
  y,x=np.divmod(pix,ids.shape[1])
  return np.stack((2*x+1,2*y+1),-1).astype('u2'),strength
 with ThreadPoolExecutor(max_workers=5)as pool:frames=list(pool.map(frame,t.views))
 positions,weights=map(np.stack,zip(*frames))
 conf=np.rint(np.where(weights>.0005,weights,0)/.1*255).clip(0,255)
 assert abs(conf-t.conf).max()<=1
 r=np.arange(n);quality=surf.T.astype('f4')
 # Lexicographic ranking: surface contribution first, opacity breaks quantized ties.
 order=np.argmax(quality+.5*weights,axis=0)
 seen=weights[order,r]>0
 donor=np.array(t.views)[order];xy=positions[order,r]
 donor[~seen]=-1
 folder=TMP/'donors';folder.mkdir(exist_ok=True)
 np.savez(folder/f'{sc}.npz',donor=donor,xy=xy)
 info=dict(scene=sc,n=n,visible=int(seen.sum()),coverage=seen.mean(),sha=hashlib.sha256(donor.tobytes()+xy.tobytes()).hexdigest())
 print(info,flush=True)
 return info
if __name__=='__main__':
 with tempfile.TemporaryDirectory(dir=TMP)as td:
  path=Path(td);ray=ob.build(path)
  write(ROOT/'metrics/donors.csv',[compute(s,path,ray)for s in SCENES])
