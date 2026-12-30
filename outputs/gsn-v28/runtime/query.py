"""SAM2 only. Single ray -> one immutable selection of Gaussian IDs. No labels or evaluation input."""
from pathlib import Path
import sys, argparse
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent/'context/code'),str(P.parents[1]/'gsn-v26/raw/optics/code')]
from engine import *
from generate import geometry
opt=C.CDLL(str(U/'runtime/ray.so'))
opt.spatial.argtypes=[C.c_ulong,p];opt.spatial.restype=p
opt.screen.argtypes=[p,p];opt.screen.restype=i
opt.release.argtypes=[p];opt.release.restype=None

class Scene:
 def __init__(self,scene,mode='Scale'):
    if scene not in SCENES:raise ValueError(scene)
    tic=time.perf_counter()
    self.cams={v['view']:v for v in read(O/'gsn-v23/objects/cameras.json')[scene]}
    xyz=geometry(scene,TEACHER)
    if sha(xyz)!=read(D/f'optics/metrics/{scene}_sam2.json')['geometry10']:raise ValueError('Incompatible geometry')
    self.field=Field(load(scene),"Context",P.parent/"reach/models") if mode=="Reach" else Field(load(scene),mode);self.tree=opt.spatial(len(xyz),ptr(xyz))
    if not self.tree:self.field.close();raise ValueError('Invalid spatial index')
    self.setup_ms=(time.perf_counter()-tic)*1000
 def close(self):
    if self.tree:opt.release(self.tree);self.tree=None
    self.field.close()
 def __enter__(self):return self
 def __exit__(self,*exc):self.close()
 def click(self,view,x,y):
    c=self.cams[view]
    if not (0<=x<c['size'][0] and 0<=y<c['size'][1]):raise ValueError('Pixel outside the image')
    return self.ray(c['R'],c['T'],c['K'],x,y)
 def multi(self,prompts):
    """[(view, x, y, positive)] -> one simultaneous simulation in world coordinates."""
    pts=[]
    for view,x,y,label in prompts:
        c=self.cams[view]
        if not (0<=x<c['size'][0] and 0<=y<c['size'][1]):raise ValueError('Pixel outside the image')
        xyz=np.array([*c['R'],*c['T'],*c['K'],x,y],dtype='f8')
        z=opt.screen(self.tree,ptr(xyz))
        if z<0:raise ValueError('No Gaussian on this ray')
        pts.append((int(z),int(label)))
    return self.field.multi(pts)
 def ray(self,R,T,K,x,y):
    """R flat length 9, T length 3, K=[fx,fy,cx,cy] in project camera convention. Not thread safe."""
    if not self.tree:raise RuntimeError('Closed')
    start=time.perf_counter()
    ray=np.array([*R,*T,*K,x,y],dtype='f8')
    if ray.shape!=(18,)or not np.isfinite(ray).all()or min(ray[12:14])<=0:raise ValueError('Invalid ray')
    seed=opt.screen(self.tree,ptr(ray));tick=time.perf_counter()
    if seed< -1:raise ValueError('Invalid geometry')
    r=self.field.click(seed,diagnostics=False);r['ids']=self.field.ids[:r['n']].copy()
    r.update(pick_ms=(tick-start)*1000,total_ms=(time.perf_counter()-start)*1000)
    return r
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('scene',choices=SCENES)
 for name in ('view','x','y'):ap.add_argument(name,type=int)
 ap.add_argument('--mode',choices=['Scale','Context','Linear','Reach'],default='Scale')
 ap.add_argument('--save',type=Path)
 a=ap.parse_args()
 with Scene(a.scene,a.mode) as m:
    z=m.click(a.view,a.x,a.y);ids=z.pop('ids')
    if a.save:
        with a.save.open('xb')as f:np.save(f,ids,allow_pickle=False)
    print(json.dumps(dict(**z,scene=a.scene,teacher=TEACHER,arm=a.mode,setup_ms=m.setup_ms,ids_sha256=sha(ids)),indent=1))
