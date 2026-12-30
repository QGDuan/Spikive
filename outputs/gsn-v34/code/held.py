"""Measure fixed, unmodified cameras. No held images enter the training process."""
from base34 import *
from PIL import Image
import argparse
@torch.no_grad()
def measure(s,arm,extra,raw=False):
 d=directory(s,arm);base=baseline(s)
 dst=H/'qa'/(arm+'_native' if raw else arm)/(s+('_all' if extra else '')+'.json')
 if dst.exists():return
 done=read(d/'done.json')
 assert read(base/'sam2.json')['ply_sha']==done['ref']
 new=op.Scene(d/'sam2.ply');old=op.Scene(base/'sam2.ply')
 ref=read(N/'qa/held'/('d_'+s+'.json'))
 info={v['view']:v for v in ref['views']}
 rows=[]
 if raw:from native import native
 for v,x,c in (native(s,False) if raw else frames(s,False,extra)):
  assert v not in done['train']
  stats={};gt=op.image(x);cfg=op.setting(c,3)
  for a,m in [('old',old),('next',new)]:
   y,alpha=fast(m,cfg)
   stats[a]=op.metrics(y,gt,alpha)
   if not raw and v in info and a=='old':
    assert info[v]['image']==sha(x)
    assert abs(stats[a]['psnr']-info[v]['next']['psnr'])<.0002
   if v==sorted(info)[0] and not raw:
    f=H/'figures'/arm/s;f.mkdir(exist_ok=True,parents=True)
    Image.fromarray(op.pic(y)).save(f/(a+'.png'))
    if a=='old':Image.fromarray(x).save(f/'gt.png')
  rows.append(dict(view=v,part='held' if v in info else 'extra',im=sha(x),**stats))
 print(s,arm,len(rows),*[round(np.mean([r[b][k]for r in rows if r['part']=='held']),5) for k in ('psnr','ssim','coverage')for b in ('old','next')],flush=True)
 assert sum(r['part']=='held' for r in rows)==4
 write(dst,dict(arm=arm,scene=s,ref=done['ref'],cloud=done['field']['cloud'],rows=rows))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('scenes',nargs='+',choices=sources);a.add_argument('--arm',default='surface');a.add_argument('--extra',action='store_true');a.add_argument('--follow',action='store_true')
 z=a.parse_args();settings();wait=z.scenes.copy()
 while wait:
  for s in wait.copy():
   if not (directory(s,z.arm)/'done.json').exists():continue
   measure(s,z.arm,z.extra);wait.remove(s);torch.cuda.empty_cache()
  if not z.follow:break
  if wait:time.sleep(4)
