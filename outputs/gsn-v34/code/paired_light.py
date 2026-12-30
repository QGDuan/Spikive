"""Paired photographs, common sensor support, no coordinates shared between learned bases."""
from paired_eval import *
def cka(x,y,w):
 def center(z):return (z-(w*z).sum(0,keepdim=True))*w.sqrt()
 a,b=center(x),center(y)
 return float((a.T@b).square().sum()/((a.T@a).norm()*(b.T@b).norm()).clamp_min(1e-15))
@torch.inference_mode()
def measure(s,e):
 dst=X/'light'/s
 if (dst/'done.json').exists():return
 cam=get(s);k=names[s]
 roots={'core':N/'current'/k,'v33':geometry(s,'v33'),'v34':geometry(s,'v34')}
 net={};meta={}
 for b,p in roots.items():
  meta[b]=read(p/'sam2.json')['ply_sha']
  assert sha((p/'sam2.ply').read_bytes())==meta[b]
  m=op.Scene(p/'sam2.ply');f=tensor(m.base[:,61:93]);net[b]=(m,f)
 results=[]
 for v in sorted(groups(s)):
  d=cam[v];x=photo(d);gt=op.image(x);valid,warp=grid(d)
  w,h=d['old']['size'];assert x.shape==(h,w,3)
  raw,_=e.extract(x);assert tuple(raw.shape)==(64,64,256)
  raw=raw.reshape(-1,256).float()
  row=dict(scene=k,extension=s,view=v,file=d['raw'],registered=band(d)=='direct',core_role=d['core_role'],new_role=d['new_role'],native=d['native'],hash=sha(x))
  support=tensor(valid.astype(np.float32));f2={}
  for b,(m,f) in net.items():
   c=d['old' if b=='core' else 'new']
   y,a=fast(m,op.setting(c,3))
   field,alpha=feature(m,f,c)
   if b!='core':
    y=warp(y);field=F.normalize(warp(field),dim=0);alpha=warp(alpha[None])[0]
   f2[b]=field;support=torch.minimum(support,alpha.clamp(0,1))
   row[b+'_psnr']=float(-10*torch.log10((y.clamp(0,1)-gt).square()[:,valid].mean()))
   row[b+'_coverage']=float(alpha[valid].mean())
  def pool(t):return F.adaptive_avg_pool2d(t,(64,64)).flatten(1).T
  mass=pool(support[None]);wt=mass/mass.sum()
  row['weight']=float(mass.mean())
  for b in net:
   f2[b]=pool(f2[b]*support[None])/mass.clamp_min(1e-10)
   row[b+'_cka']=cka(f2[b],raw,wt)
  row['core_v34_cka']=cka(f2['core'],f2['v34'],wt);row['v33_v34_cka']=cka(f2['v33'],f2['v34'],wt)
  assert all(np.isfinite(row[b+'_cka']) and 0<=row[b+'_cka']<=1.0001 for b in net)
  results.append(row)
  del f2,field,support
 scores(dst/'views.csv',results)
 write(dst/'done.json',dict(models=meta,encoder=e.check,sha=sha((dst/'views.csv').read_bytes())))
 print(s,len(results),*[round(np.mean([r[b+'_'+p]for r in results]),5)for p in ('psnr','cka')for b in net],flush=True)
if __name__=='__main__':
 settings();torch.cuda.set_per_process_memory_fraction(.18);e=Frozen();todo=list(names)
 while todo:
  for s in todo.copy():
   if not (geometry(s,'v34')/'done.json').is_file():continue
   measure(s,e);torch.cuda.empty_cache();todo.remove(s)
  if todo:time.sleep(5)
