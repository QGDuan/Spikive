"""Interactive one-field CPU queries using full native feature rows. Requires no prompt files."""
import sys, argparse
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent/'radius/code'),str(P.parent/'raw/optics/code')]
from run import *
from generate import geometry
opt=C.CDLL(str(P/'ray.so'))
opt.spatial.argtypes=[C.c_ulong,C.c_void_p];opt.spatial.restype=C.c_void_p
opt.screen.argtypes=[C.c_void_p,C.c_void_p];opt.screen.restype=C.c_int
opt.release.argtypes=[C.c_void_p];opt.release.restype=None
class Scene:
 def __init__(self,scene,teacher,arm='Radius'):
  if scene not in SCENES or teacher not in TEACHERS or arm not in ARMS:raise ValueError('Unknown selection')
  tic=time.perf_counter()
  self.cams={c['view']:c for c in read(O/'gsn-v23/objects/cameras.json')[scene]}
  g=geometry(scene,teacher)
  if sha(g)!=read(D/f'optics/metrics/{scene}_{teacher}.json')['geometry10']:raise ValueError('Geometry mismatch')
  self.field=Field(loaded(scene,teacher),arm)
  self.tree=opt.spatial(len(g),ptr(g))
  if not self.tree:self.field.close();raise ValueError('Invalid geometry')
  self.setup_ms=(time.perf_counter()-tic)*1000
 def __enter__(self):return self
 def __exit__(self,*exc):self.close()
 def close(self):
  if self.tree:opt.release(self.tree);self.tree=None
  self.field.close()
 def click(self,view,x,y):
  if not self.tree:raise RuntimeError('Field closed')
  begin=time.perf_counter()
  c=self.cams[view]
  if not(0<=x<c['size'][0] and 0<=y<c['size'][1]):raise ValueError('Out of image')
  ray=np.array(c['R']+c['T']+c['K']+[x,y],dtype='f8')
  if ray.shape!=(18,)or not np.isfinite(ray).all():raise ValueError('Invalid ray')
  seed=opt.screen(self.tree,ptr(ray))
  before=time.perf_counter()
  if seed< -1:raise ValueError('Invalid geometry')
  result=self.field.click(seed,diagnostics=False)
  result['ids']=self.field.ids[:result['n']].copy()
  end=time.perf_counter()
  result.update(pick_ms=(before-begin)*1000,total_ms=(end-begin)*1000)
  return result
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument('scene',choices=SCENES);a.add_argument('teacher',choices=TEACHERS)
 for name in ('view','x','y'):a.add_argument(name,type=int)
 a.add_argument('--arm',choices=ARMS,default=ARMS[0]);a.add_argument('--save',type=Path)
 args=a.parse_args()
 with Scene(args.scene,args.teacher,args.arm) as scene:
  z=scene.click(args.view,args.x,args.y);ids=z.pop('ids')
  if args.save:
   with args.save.open('xb')as out:np.save(out,ids,allow_pickle=False)
  print(json.dumps(dict(**z,scene=args.scene,teacher=args.teacher,arm=args.arm,setup_ms=scene.setup_ms,ids_sha256=sha(ids)),indent=1))
