from model7 import *
import csv,time
from PIL import Image
from stage5 import SCENES
from input5_geometry import workspace
from teacher6 import Teacher6
def plan():
 records={}
 for sc in SCENES:
  t=Teacher6(sc)
  train=t.views;test=t.meta['eval_views']
  assert len(train)==15 and not set(train)&set(test)
  src=workspace(sc)/'images_undistorted'
  pix={int(a.stem):a for a in src.iterdir()if a.stem.isdigit()}
  records[sc]=dict(train=train,test=test,n=t.n,files={str(v):pix[v].name for v in train+test})
 (ROOT/'plan.json').write_text(json.dumps(records,indent=1))
@torch.inference_mode()
def run(name,select,device):
 cfg=json.loads((ROOT/'plan.json').read_text())
 target=TMP/'grids'/name;target.mkdir(parents=True,exist_ok=True)
 t=time.monotonic();model=load(name,device)
 print('loaded',name,device,time.monotonic()-t,flush=True)
 for sc in select:
  info=cfg[sc];path=target/sc;path.mkdir(exist_ok=True)
  for v in info['train']+info['test']:
   tag=path/f'{v}.npz'
   if tag.is_file():continue
   source=workspace(sc)/'images_undistorted'/info['files'][str(v)]
   with Image.open(source)as im:rgb=np.array(im.convert('RGB'))
   t=time.monotonic();out=model.extract(rgb);a={};stats=[]
   assert 'native'in out
   for key,z in out.items():
    assert z.ndim==3 and z.size(0)>0 and torch.isfinite(z).all()
    a[key]=z.detach().cpu().float().numpy().astype('<f2')
    assert np.isfinite(a[key]).all()
    stats.append((key,list(z.shape)))
   elapsed=time.monotonic()-t
   peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0
   with tag.with_suffix('.tmp').open('wb')as f:
    np.savez(f,**a,rgb=np.array(rgb.shape),seconds=elapsed,peak=peak,sha=hashlib.sha256(rgb).hexdigest())
   tag.with_suffix('.tmp').replace(tag)
   print(name,sc,v,stats,round(elapsed,3),round(peak),flush=True)
   del a,out
if __name__=='__main__':
 if sys.argv[1]=='plan':plan()
 else:
  if 'GSN7_GPU_LIMIT'in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['GSN7_GPU_LIMIT']))
  run(sys.argv[1],sys.argv[2:] or SCENES,os.getenv('GSN7_DEVICE','cuda'))
