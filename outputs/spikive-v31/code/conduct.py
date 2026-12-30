"""A separate development control. Single-pulse optical feedback using the native response grid."""
import sys
from pathlib import Path
T=Path(__file__).resolve().parents[1];sys.path.insert(0,str(T/'free/code'))
from core31 import *
@t.inference_mode()
def test(s):
 conf=read(U/f'work/trial2/{s}.json');key='SpectrumCompress'
 conf['default']=key
 f=Field(s,conf);e=f.e;m=f.models[key];w=f.prepare(key);c=f.ctx;c.policy='Spectrum'
 sub=e.obs.long()
 cells,ix=t.where(sub>=0)
 target=sub[cells,ix];del sub
 source=read(OLD.parent/'judge/seeds.json')[s]
 outdir=T/'association/dev/signal';outdir.mkdir(parents=True,exist_ok=True)
 pred={}
 # relay currents in integer units for deterministic scatter
 def stats(j,k,n):
  y=t.zeros(n,device='cuda',dtype=t.int64)
  y.scatter_add_(0,j,k)
  return y.float()
 n=e.n
 for seed in source:
  a,r,z=c.inputs(seed)
  common=(e.f&e.f[seed])!=0
  power=(a*common).double()
  den=stats(target,common[cells].long(),4096*15)
  num=stats(target,(power[cells]*2**24).round().long(),4096*15)/2**24
  # Count the strength transferred by other neurons that observed the same
  # token but also have direct physical overlap with the seed in another view.
  use=(e.obs[seed,ix]<0)&((den[target]-common[cells].float())>0)
  evidence=(num[target]-power[cells].float())/(den[target]-common[cells].float()).clamp_min(1)
  cnt=stats(cells,use.long(),n)
  val=stats(cells,(evidence*use*2**20).round().long(),n)/2**20/cnt.clamp_min(1)
  change=t.where(cnt>0,val-a,0.)
  assert (cnt[cells]>=0).all()
  for k,sim in [('Direct',a),('Missing',a+change*(~common)),('Soft',a+.5*change*(~common)),('Blend',a+.25*change),('Coincide',a+.5*change),('Support',a+.5*change.clamp_min(0)),('Veto',a+.5*change.clamp_max(0))]:
   b=current(sim,r,z,m);b[~c.visible]=-1000
   if not c.visible[seed]:b.fill_(-1000.)
   amp=cpu(t.sigmoid(m['emit']*sim))
   v=send(seed,16,f.dst,w,cpu(b),amp,m['G'],m['rho'])
   pred.setdefault(k,[]).append(pack(v['ids'],n))
 a0=np.stack(pred['Direct'])
 with np.load(U/f'dev/trial2/{s}.npz')as data:
  assert np.array_equal(data[key],a0)
  pred['V30Observed']=data['V30Observed']
 np.savez_compressed(outdir/f'{s}.npz',**pred)
 print(s,len(source),t.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':
 setup();t.cuda.set_per_process_memory_fraction(.118)
 for s in SCENES:test(s);t.cuda.empty_cache()
