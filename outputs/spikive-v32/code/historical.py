"""Scalar response analysis, previous V31 addresses only. Read labels and groups in a separate diagnostic."""
from pathlib import Path
import sys
T=Path(__file__).resolve().parents[1];V=T.parent/'spikive-v31'
sys.path.insert(0,str(V/'free/code'))
from core31 import *
sys.path.insert(0,str(V/'code'))
from plus import QueryContext
import pandas as pd
@t.inference_mode()
def run(s,ids):
 e=scene(s)
 c=QueryContext(Context(e,statistics(e),ALL,'Conditional'));c.policy='Conditional'
 valid=c.visible
 VV=t.arange(15,device='cuda')
 indices=t.arange(4096,device='cuda')
 out=[]
 for q,seed in enumerate(ids):
  a,C,z=c.inputs(seed);mu,sd=c.mean,c.sd;u=e.obs[seed];good=u>=0
  b=e.tab[VV,(u%4096).long()]
  rr=(indices[None]%64-u[:,None]%64).abs().maximum((indices[None]//64-(u[:,None]%4096)//64).abs())
  which=(e.obs>=0)&good
  count=which.sum(1)
  mix=t.where(which,b.flatten()[e.obs.clamp_min(0)],0.)
  assert t.max(t.where(count>0, (mix.sum(1)/count.clamp_min(1)-a).abs(),0.))<1e-4
  disp=(((mix-a[:,None]).square()*which).sum(1)/(count-1).clamp_min(1)).sqrt()
  r=a[valid].mean();row=dict(scene=s,i=q,seed=seed,K=int(good.sum()),D=float(c.wide[seed]),P=float(c.pop),C=float(C),R=float(r),Z=float(z),mean=float(mu),sd=float(sd),
               S=float(a[valid].std()),sup=float((count[valid]>1).float().mean()),var=float(disp[count>1].mean()))
  for rad in [1,2,4,8,16,32,64]:
   mask=(rr>rad//2)&(rr<=rad)
   score=(b*mask).sum(1)/mask.sum(1).clamp_min(1)
   row['r'+str(rad)]=float(score[good].mean())
   row['std'+str(rad)]=float(score[good].std(unbiased=False))
  row['bg']=float(b[good].mean());row['f2']=float(b[good].square().mean());row['f4']=float(b[good].pow(4).mean())
  row['rv']=float(((count>1)&valid).float().mean())
  out.append(row)
 return out
if __name__=='__main__':
 setup();t.cuda.set_per_process_memory_fraction(.17)
 data=[]
 for s,ids in read(V/'judge/new-seeds.json').items():
  data+=run(s,ids);t.cuda.empty_cache();print(s,len(data),flush=True)
  pd.DataFrame(data).to_csv(T/'dev/signals.csv',index=False)

