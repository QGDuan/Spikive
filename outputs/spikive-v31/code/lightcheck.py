"""Measurement only. Same camera/calibration and target bytes across arms, kept out of optimisation."""
from rgb import *
import paired_eval as p
import csv
from PIL import Image
from PIL.ImageOps import contain
arm=os.environ.get('CHECK_ARM','rgb');assert arm in ('rgb','final','color');dst=T/'metrics'/arm;dst.mkdir(exist_ok=True,parents=True)
def plate(name,xx):
 frames=[contain(Image.fromarray(op.pic(x).astype('u1')),(546,365))for x in xx]
 sheet=Image.new('RGB',(frames[0].width*3,frames[0].height))
 for j,im in enumerate(frames):sheet.paste(im,(j*im.width,0))
 sheet.save(dst/(name+'.jpg'),quality=94)
@torch.no_grad()
def run(s):
 tag='d_'+s;src=H/'current'/tag;new=L/arm/tag
 if (dst/(tag+'.json')).exists():return
 a=read(src/'sam2.json');z=read(new/'sam2.json')
 x=op.Scene(src/'sam2.ply');y=op.Scene(new/'sam2.ply')
 assert np.array_equal(x.base[:,61:],y.base[:,61:]) and np.array_equal(x.base[:,:6],y.base[:,:6])
 row=[]
 scores={int(r['view']):r for r in csv.DictReader((O/'gsn-v35/metrics/held.csv').open())if r['scene']==tag}
 for i,img,c in b.frames(s,False):
  gt=op.image(img);assert sha(img)==scores[i]['rgb']
  r=dict(scene=tag,view=i,group='held',hash=sha(img),filename=c.get('raw_name',c.get('name','')))
  xx=[gt]
  for label,m in zip(('old','new'),(x,y)):
   rgb,alpha=b.fast(m,op.setting(c,3));xx.append(rgb)
   for k,v in op.metrics(rgb,gt,alpha).items():r[label+'_'+k]=v
  assert abs(r['old_psnr']-float(scores[i]['psnr']))<.003,(r,scores[i])
  if not row:plate(tag,xx)
  row.append(r)
 print(tag,len(row),*[round(float(np.mean([r[j]for r in row])),5)for j in ('old_psnr','new_psnr','old_ssim','new_ssim')])
 if s in ['room','Horse','Truck','dtu_24','scan97','garden','bonsai']:
  views=p.get(s)
  for i in sorted(p.groups(s)):
   d=views[i];im=p.photo(d);gt=op.image(im);valid,warp=p.grid(d);xx=[gt]
   r=dict(scene=tag,view=i,group='paired',role=d['new_role'],hash=sha(im),filename=d['raw'])
   for label,m in zip(('old','new'),(x,y)):
    rgb,alpha=b.fast(m,op.setting(d['new'],3))
    rgb=warp(rgb);xx.append(rgb)
    r[label+'_psnr']=float(-10*torch.log10((rgb.clamp(0,1)-gt).square()[:,valid].mean()))
    r[label+'_coverage']=float(warp(alpha[None])[0][valid].mean())
   if i==min(p.groups(s)):plate(tag+'_paired',xx)
   row.append(r)
 write(dst/(tag+'.json'),dict(views=row,old=a['ply_sha'],new=z['ply_sha'],feature=z['feature_sha'],xyz=z['xyz_sha']))
def summarize():
 for group in ['held','paired']:
  table=[r for f in sorted(dst.glob('d_*.json')) for r in read(f)['views'] if r['group']==group]
  if table:p.scores(dst/(group+'.csv'),table)
if __name__=='__main__':
 b.settings();torch.cuda.set_per_process_memory_fraction(.12)
 for s in sys.argv[1:]or todo:
  while not (L/arm/('d_'+s)/'sam2.json').is_file():time.sleep(4)
  run(s);torch.cuda.empty_cache();summarize()

