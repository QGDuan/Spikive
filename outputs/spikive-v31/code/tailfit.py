"""Correct concentrated undercoverage using only training residuals. All scenes use the same sampling law."""
from rgb import *
def second(s):
 tag='d_'+s;dest=L/'final'/tag
 if (dest/'sam2.json').exists():return
 src=L/'rgb'/tag;meta=read(src/'sam2.json');info=read(src/'train.json')
 t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
 m=op.Scene(src/'sam2.ply');data={};diag=[]
 ref=m.radius.detach().clone()
 for i,x,c in b.frames(s):
  cfg=op.rs(c)
  z=torch.as_tensor(x.copy(),dtype=torch.uint8).permute(2,0,1).contiguous().pin_memory()
  data[i]=(z,cfg)
  with torch.no_grad():
   y,_,aux,_=op.draw(m,cfg)
   err=(y.clamp(0,1)-z.to('cuda',non_blocking=True).float()/255.).square().mean(0)
   loss=err.mean()
   diag.append(dict(view=i,mse=float(loss),uncovered=float((err*(1.-aux[1].clamp(0,1))).mean()),alpha=float(aux[1].mean())))
 ids=list(data);assert ids==info['train']
 # Equal chance for every camera in the stratified pass. Repeated exposures follow the
 # residual energy that passed through an unfilled surface; target RGB, not alpha=1.
 prob=np.array([r['uncovered']for r in diag])+1.e-10;prob=prob/prob.sum()
 rng=np.random.default_rng(3102)
 repeats=max(112,len(ids))
 seq=rng.permutation(np.r_[ids,rng.choice(ids,size=repeats,p=prob)])
 rates=[.0017,.000085,.013,.0023,.00056]
 params=[m.dc,m.rest,m.op,m.radius,m.quat]
 opt=torch.optim.Adam([dict(params=[p],lr=r) for p,r in zip(params,rates)],eps=1.e-15,fused=True)
 print(tag,len(ids),int(1/prob.dot(prob)),len(seq),round(time.monotonic()-t0,2))
 for step,i in enumerate(seq,1):
  x,cfg=data[i];gt=x.to('cuda',non_blocking=True).float()/255.
  for r,g in zip(rates,opt.param_groups):g['lr']=r*(.07+.465*(1+math.cos(math.pi*step/len(seq))))
  opt.zero_grad(set_to_none=True)
  y,rad,aux,uv=op.draw(m,cfg,False)
  res=y-gt
  loss=.66*(res.square()+1.e-5).sqrt().mean()+.34*res.square().mean()+.19*(1-op.structural(y,gt))
  loss.backward();opt.step()
  with torch.no_grad():
   m.radius.clamp_(min=ref-math.log(2),max=ref+math.log(2))
 assert math.isfinite(loss.item())
 del opt,data,gt,y,aux,rad,uv
 out=L/'retry'/tag;out.mkdir(exist_ok=True,parents=True)
 a=m.export(out/'sam2.ply')
 for k in ['n','feature_sha','xyz_sha','header']:assert a[k]==meta[k]
 z=np.memmap(out/'sam2.ply',dtype='<f4',mode='r',offset=a['header'],shape=(a['n'],110))
 a.update(geometry_sha=sha(z[:,:61]),parent=meta['ply_sha'],train_views=len(ids),size=c['size'],steps=meta['steps']+len(seq),
          role='V31 RGB with fixed physical addresses. Frozen V43 576D field separate.',observed=meta.get('observed'))
 write(out/'sam2.json',a)
 write(out/'train.json',dict(scene=tag,base=str(src),model=a,seq_sha=sha(seq),train=ids,diagnostic=diag,probability=prob.tolist(),sequence=seq.tolist(),
   rates=rates,peak_mib=torch.cuda.max_memory_allocated()/2**20,sec=time.monotonic()-t0))
 dest.parent.mkdir(parents=True,exist_ok=True);out.rename(dest)
 print('published',tag,round(time.monotonic()-t0,2))
if __name__=='__main__':
 b.settings();torch.cuda.set_per_process_memory_fraction(.22)
 for s in sys.argv[1:] or todo:
  while not (L/'rgb'/('d_'+s)/'sam2.json').is_file():time.sleep(5)
  second(s);gc.collect();torch.cuda.empty_cache()

