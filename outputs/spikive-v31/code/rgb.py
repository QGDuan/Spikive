"""Identity-preserving FHGS photometric refinement. No labels, prompts, W14 responses or held-out frames."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import sys, math, time, gc, os, numpy as np
T=Path(__file__).resolve().parents[1];O=T.parent;H=O/'gsn-v34';L=Path((_sp_data + '/spikive-v31'))
sys.path.insert(0,str(H/'code'))
import base34 as b
op=b.op;torch=b.torch;F=b.F;read=b.read;write=b.write;sha=b.sha
first=['room','Horse','dtu_15','bicycle','Barn','Train','dtu_23','scan24']
todo=first+sorted(set(b.sources)-set(first))
def train(s):
 tag='d_'+s;dest=L/'rgb'/tag
 if (dest/'sam2.json').exists():return
 src=H/'current'/tag
 meta=read(src/'sam2.json');cfg=read(src/'input.json')
 t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
 m=op.Scene(src/'sam2.ply')
 data={}
 for i,x,c in b.frames(s):
  data[i]=(torch.as_tensor(x.copy(),dtype=torch.uint8,device='cuda').permute(2,0,1).contiguous(),op.rs(c))
 ids=sorted(data)
 assert ids==sorted(cfg['train']) and not set(ids)&set(cfg['held']+cfg['unused'])
 rng=np.random.default_rng(3101)
 epochs=max(3,math.ceil(270/len(ids)))
 seq=np.concatenate([rng.permutation(ids) for _ in range(epochs)])
 rates=[.0024,.00012,.012,.00185,.0006]
 params=[m.dc,m.rest,m.op,m.radius,m.quat]
 opt=torch.optim.Adam([dict(params=[p],lr=r) for p,r in zip(params,rates)],eps=1.e-15,fused=True)
 ref=m.radius.detach().clone()
 print('train',tag,m.n,len(ids),c['size'],len(seq),round(time.monotonic()-t0,2))
 trace=[]
 for step,i in enumerate(seq,1):
  x,cfg=data[i];gt=x.float()/255.
  for r,g in zip(rates,opt.param_groups):g['lr']=r*(.10+.45*(1+math.cos(math.pi*step/len(seq))))
  opt.zero_grad(set_to_none=True)
  y,rad,aux,uv=op.draw(m,cfg,False)
  residual=y-gt
  # Charbonnier gives finite influence at occlusions. The squared term rebalances
  # the strong tails from uncovered surfaces, with structural supervision at half resolution.
  l1=(residual.square()+.000016).sqrt().mean()
  loss=.70*l1+.30*residual.square().mean()+.14*(1-op.structural(F.avg_pool2d(y,2),F.avg_pool2d(gt,2)))
  loss.backward();opt.step()
  with torch.no_grad():
   m.radius.clamp_(min=ref-math.log(2),max=ref+math.log(2))
  if step%len(ids)==0 or step==1:
   assert math.isfinite(loss.item())
   trace.append(dict(step=step,loss=float(loss.detach()),sec=time.monotonic()-t0))
   print(tag,step,round(trace[-1]['sec'],1),round(trace[-1]['loss'],5))
 del opt,data,gt,y,aux,rad,uv
 out=L/'fit'/tag;out.mkdir(exist_ok=True,parents=True)
 a=m.export(out/'sam2.ply')
 for k in ['n','feature_sha','xyz_sha','header']:assert a[k]==meta[k]
 z=np.memmap(out/'sam2.ply',dtype='<f4',mode='r',offset=a['header'],shape=(a['n'],110))
 a.update(geometry_sha=sha(z[:,:61]),parent=meta['ply_sha'],train_views=len(ids),size=c['size'],steps=len(seq),
          role='V31 optics only. Raw frozen 576D features live in a separate field.',observed=meta.get('observed'))
 write(out/'sam2.json',a)
 write(out/'train.json',dict(scene=tag,base=str(src),config_sha=sha((src/'input.json').read_bytes()),model=a,seq_sha=sha(seq),train=ids,
    epochs=epochs,rates=rates,log=trace,peak_mib=torch.cuda.max_memory_allocated()/2**20,sec=time.monotonic()-t0))
 dest.parent.mkdir(parents=True,exist_ok=True);out.rename(dest)
 print('published',tag,round(time.monotonic()-t0,2))
if __name__=='__main__':
 b.settings();torch.cuda.set_per_process_memory_fraction(.34)
 for s in sys.argv[1:] or todo:
  assert s in b.sources
  train(s);gc.collect();torch.cuda.empty_cache()

