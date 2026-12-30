"""Training only. Estimate remaining spatial error in the measured sensor frame.
Every child keeps its parent's native decoder address. No mask, class, click or test input."""
from base34 import *
import argparse
def train(s,arm,steps,split):
 dest=directory(s,arm);dest.mkdir(exist_ok=True,parents=True)
 if (dest/'done.json').exists():return
 t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
 base=baseline(s);r=read(base/'sam2.json');p,_=op.read_plan(s);extent=p['extent']
 m=op.Surface(base/'sam2.ply',extent);n=m.n
 data={}
 for i,x,c in frames(s):
  data[i]=torch.as_tensor(x.copy(),dtype=torch.uint8,device='cuda').permute(2,0,1).contiguous(),op.rs(c)
 rng=np.random.default_rng(3401)
 ids=sorted(data)
 seq=np.concatenate([rng.permutation(ids) for _ in range(1+steps//len(ids))])[:steps]
 w,h=c['size']
 # Square-root of footprint area controls refinement when the pixel count exceeds the surfel count.
 delta=min(int(.17*math.sqrt(w*h*n)),round(n*1.2)) if split else 0
 target=n+delta
 print('start',s,n,len(ids),w,h,extent,target,round(time.monotonic()-t0,1),flush=True)
 lr=[.000054*extent,.0027,.000135,.021,.0026,.00088]
 m.setup(lr);trace=[]
 block=steps//10
 for step,i in enumerate(seq,1):
  x,cfg=data[i]
  gt=x.float()/255.
  t=step/steps
  for j,(rate,g)in enumerate(zip(lr,m.opt.param_groups)):
   g['lr']=rate*(.045**t if j==0 else .10+.90*.5*(1+math.cos(math.pi*t)))
  m.opt.zero_grad(set_to_none=True)
  tracking=bool(split and step<=4*block)
  y,rad,aux,uv=op.draw(m,cfg,tracking)
  l1=F.l1_loss(y,gt)
  loss=.8*l1+.2*(1-op.structural(y,gt))
  loss.backward()
  if tracking:m.observe(uv,rad)
  m.opt.step()
  if tracking and step%block==0:
   m.grow(round(n*(target/n)**(step/(4*block))),lr)
  if step%block==0 or step==steps:
   assert math.isfinite(loss.item())
   trace.append(dict(t=step,loss=float(loss.detach()),l1=float(l1.detach()),n=m.n,sec=time.monotonic()-t0))
   print(s,step,m.n,round(trace[-1]['sec'],2),round(trace[-1]['l1'],4),flush=True)
 del data,aux,y,uv,m.opt
 info=m.freeze(dest,s)
 write(dest/'done.json',dict(arm=arm,train=ids,n=m.n,ref=r['ply_sha'],config=sha((base/'input.json').read_bytes()),lr=lr,
       schedule=sha(seq),size=[w,h],split=split,target=target,steps=steps,log=trace,
       seconds=time.monotonic()-t0,peakMiB=torch.cuda.max_memory_allocated()/2**20,field=info))
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('scenes',nargs='+',choices=sources)
 a.add_argument('--arm',default='surface')
 a.add_argument('--steps',type=int,default=2400)
 a.add_argument('--fixed',action='store_true')
 x=a.parse_args();settings()
 for s in x.scenes:
  train(s,x.arm,x.steps,not x.fixed);torch.cuda.empty_cache()
