"""Immutable teacher loader and ordered single-ray replay. No mask postprocessing."""
import os,sys,time,json,gc,functools
from pathlib import Path
import numpy as np
import joint6 as j
import probe7 as data
from table6 import read,write
from grid7 import plan
ROOT=Path(__file__).resolve().parents[1]
TMP=data.TMP
MET=ROOT/'metrics'
MODELS=ROOT/'models'
TEACHERS=('live','sam1','sam2','dinov3','radio')
def open_scene(sc,name,native=False,threads=4):
 if name.endswith('_prompt'):
  from prompt8 import decoder
  z=decoder(sc,name.split('_')[0],threads=threads)
 elif not native:z=j.Decoder(sc,threads=threads)
 if native:
  from native8 import decoder
  z=decoder(sc,name.split("_")[0],threads=threads)
 if name.endswith('_refine'):
  from refine8 import field
  data.rebind(z,field(sc,name.split('_')[0],False)[0])
 elif name!='live':
  data.rebind(z,data.assign(sc,name.split('_')[0]+'_full'))
 z.f.f.flags.writeable=False
 z.frozen_sha=j.digest(z.f.f)
 return z
def run(z,method,observed=True,verify=False,mode=0):
 import eval6
 qs=eval6.tasks(z.sc)
 head='observed' if observed else 'joint'
 rows=[];out=[]
 z.clicks([qs[0]['seed']],head,1,mode=mode)
 for idx,q in enumerate(qs):
  seed=q['seed']
  c=time.thread_time_ns();a=time.perf_counter_ns()
  ids=z.clicks([seed],head,1,mode=mode)[0]
  dt=time.perf_counter_ns()-a;cpu=time.thread_time_ns()-c
  assert (seed<0 and not len(ids))or(seed>=0 and ids[0]==seed)
  rows.append(dict(method=method,scene=z.sc,index=idx,seed=seed,ms=dt/1.e6,cpu_ms=cpu/1.e6,count=len(ids),sha256=j.digest(ids),layers=len(z.trace[0]),blocked=int(z.trace[0][:,1].sum()),**{k:q[k]for k in ('direction','idx','click','src','x','y')}))
  out.append(ids)
 assert z.frozen_sha==j.digest(z.f.f)
 if verify:
  name=method.split('_')[0]
  reference='observed'if name=='live'else name+'_full'
  where=j.HERE/'metrics/ids6.csv' if name=='live' else data.ROOT/('metrics/ids_sam2.csv'if name=='sam2'else 'metrics/ids_radio.csv' if name=='radio' else 'metrics/ids_first.csv')
  expected=[r.get('sha',r.get('sha256'))for r in read(where) if r['method']==reference and r['scene']==z.sc]
  assert expected==[r['sha256']for r in rows],(method,z.sc,len(expected),sum(x!=y['sha256'] for x,y in zip(expected,rows)))
 dest=TMP/'pred'/method;dest.mkdir(exist_ok=True,parents=True)
 write(dest/f'{z.sc}.csv',rows)
 f=dest/f'{z.sc}.npz'
 with f.with_suffix('.part').open('wb')as w:
  np.savez(w,**{method+'__ids':np.concatenate(out),method+'__offsets':np.r_[0,np.cumsum([len(a)for a in out])].astype('i8')})
 f.with_suffix('.part').replace(f)
 print(method,z.sc,len(rows),sum(map(len,out)),round(sum(a['ms']for a in rows)),flush=True)
def timings():
 logs=[]
 for folder in sorted((TMP/'pred').iterdir()):
  if not folder.is_dir()or not all((folder/f'{sc}.npz').is_file()for sc in plan):continue
  logs+=sum((read(folder/f'{sc}.csv')for sc in plan),[])
 assert len(logs)%402==0
 write(MET/'timing8.csv',logs)
if __name__=='__main__':
 if sys.argv[1]=='timings':timings()
 else:
  for sc in plan:
   for m in sys.argv[1:]:
    z=open_scene(sc,m)
    print(sc,z.n,len(z.f.quality),np.percentile(np.diff(z.f.row),[5,50,99]),np.round(np.mean(z.f.c>0),2),len(z.p.remote),z.f.rank,flush=True)
    run(z,m+'_base',True,True)
    del z;gc.collect()
