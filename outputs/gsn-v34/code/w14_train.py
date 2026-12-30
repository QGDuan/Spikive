"""Historical SAM2 W14. Refit from the exact historical decoder inputs; no prompts, mask files or target scores.
The pre-existing address lookup and W are the historical supervised comparator. Never used by Adaptive."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import json,sys,hashlib,time,os
import numpy as np
from scipy.spatial import cKDTree
H=Path(__file__).resolve().parents[1];O=H.parent;N=O/'gsn-v33';W=O/'gsn-v14';U=O/'gsn-v29/upgrade/w14'
T=Path((_sp_data + '/gsn-v34'));D=T.parent/'gsn-v26/sam2';R=H/'w14'
sys.path.insert(0,str(W/'code'))
import time12 as t,fit_terminal14 as e
def load(f):return json.loads(f.read_bytes())
def put(f,d):
 f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix('.part');tmp.write_text(json.dumps(d,indent=1,allow_nan=False));tmp.replace(f)
def field(d):
 b=load(d/'sam2.json')
 a=np.memmap(d/'sam2.ply',mode='r',dtype='<f4',offset=b['header'],shape=(b['n'],110));assert t.digest(a[:,61:93])==b['feature_sha']
 return a
class Columns:
 # Supply only the two verified fields read by the original memory-mapped data loader.
 def __init__(self,x,f):self.x=x;self.f=f
 def __getitem__(self,k):
  assert k[0]==slice(None)
  if k[1]==slice(None,3):return self.x
  assert k[1]==slice(61,93);return self.f
class Input:
 def __init__(self,x,f):self.data=Columns(x,f)
 def memmap(self,*args,**kw):
  assert kw['shape']==(len(self.data.x),110)and kw['mode']=='r'
  return self.data
 def __getattr__(self,k):return getattr(np,k)
def fit(tag,s,x,f,adj):
 folder=R/tag;folder.mkdir(exist_ok=True,parents=True)
 work=T/'fit'/s; n=len(x)
 assert n==len(f)==len(adj) and n<1048576 and f.dtype==np.float32
 key=s+'_sam2.json';inf=dict(header=0,n=n,feature_sha=t.digest(f))
 put(folder/s/'sam2.json',inf)
 if tag in ('dense','lift_dense'):adj.tofile(work/(s+'.dense.adj'))
 path=work/(s+'.adj')
 if path.is_symlink():path.unlink()
 assert not path.exists()
 path.symlink_to('adj' if tag not in ('dense','lift_dense') else s+'.dense.adj')
 for m in [t,e]:
  m.np=Input(x,f);m.ADJ=work;m.PLY=folder;m.DEST=folder/'time'
 e.target=folder/'end'
 stats=t.run((s,'sam2',min(n,65536),True));scores=e.train14((s,'sam2'))
 a=load(t.DEST/key);b=load(e.target/key)
 assert a['xyz_sha']==t.digest(x) and a['feature_sha']==b['feature']==inf['feature_sha']
 assert a['adj_sha']==b['adj']==t.digest(adj)
 # conservative count: take the full byte vectors, not approximated nearest neighbours
 unique=len(np.unique(np.ascontiguousarray(f).view('V128')))
 ok=np.linalg.norm(f,axis=1)>.5
 same=np.zeros(12)
 for j in range(12):
  ix=adj[:,j];usable=ok&ok[ix];same[j]=np.mean((f[usable]==f[ix[usable]]).all(1))
 d=dict(tag=tag,scene=s,n=n,valid=int(ok.sum()),unique=int(unique),same_neighbors=float(same.mean()),time_used=a['train']+a['valid'],budget=a['receivers'],readout_used=scores['n_fit']+scores['n_test'],
        bias=a['w'][0],gain=a['w'][3],decay=a['w'][4],threshold_at_zero=a['w'][0]-.5*a['w'][1]+a['w'][2]+a['w'][3],bce=a['bce'],gate=a['w'],sphere=b['sphere'],feature=inf['feature_sha'],adj=a['adj_sha'],xyz=a['xyz_sha'])
 if tag=='archive':
  base=U if s.startswith('d_')else W
  old=load(base/'models/time12'/key);end=load(base/'models/end14'/key)
  for k in ('feature_sha','xyz_sha','adj_sha','held_task_sha','q_train_sha','q_hold_sha','receivers','train','valid','rng','scales'):assert old[k]==a[k],(s,k,old[k],a[k])
  for k in ('feature','adj','train','test','valid'):assert end[k]==b[k],(s,k)
  d['max_dt']=float(np.abs(np.subtract(old['w'],a['w'])).max());d['max_de']=float(np.abs(np.subtract(end['sphere'],b['sphere'])).max())
 return d
def graph(x):
 row=cKDTree(x).query(x,k=13,workers=2)[1].astype('<u4')
 keep=row!=np.arange(len(x))[:,None];keep[:,-1]=keep[:,:-1].sum(1)<12
 return row[keep].reshape(len(x),12)
def run(s):
 dest=R/'check'/(s+'.json')
 if dest.exists():return
 pack=T/'fit'/s;ext=s.startswith('d_')
 adj=np.fromfile(pack/'adj','<u4').reshape(-1,12)
 scene=N/'current'/s;a=field(scene);n=len(adj)
 if ext:
  src=D/s[2:];h=np.load(src/'lineage.npz')
  f=h['source'][h['parent']];x=np.fromfile(pack/'xyz','<f4').reshape(-1,3)
  assert t.digest(f)==load(src/'sam2.json')['feature_sha']==load(src/'map.json')['features']
  assert load(src/'map.json')['steps']==2000
  for name,end in [('W','aff'),('codes','idx')]:
   assert (pack/name).read_bytes()==(U/'learn/final'/(s+'_sam2.'+end)).read_bytes()
 else:x=a[:,:3];f=a[:,61:93]
 results=[fit('archive',s,x,f,adj)]
 if ext:
  tr=load(scene/'input.json')
  original=load(src/'camera.json');fitids=load(U/'plan.json')[s]['train']
  assert original['train']==fitids and not set(fitids)&set(original['held'])
  assert all(str(i)in original['cameras'] for i in fitids)
  addr=np.fromfile(scene/'surface.i32','<i4') if (scene/'surface.i32').exists()else np.arange(n,dtype='i4')
  seeds=np.fromfile(scene/'seed_w14.i32','<i4') if (scene/'seed_w14.i32').exists()else addr
  assert np.array_equal(addr[:n],np.arange(n))
  rf=a[:n,61:93].copy();rf.tofile(pack/'new.f')
  d=results[0];d.update(views=len(fitids),native_train=len(tr['train']),overlap=int(len(set(fitids)&set(tr['train']))),active=len(addr),
    unchanged_rows=int(((a[:,61:93]==f[addr]).all(1)).sum()),old_current_mean=float((a[:,61:93]*f[addr]).sum(1).mean()),seed_surface_diff=int(np.count_nonzero(addr!=seeds)))
  results.append(fit('current',s,x,rf,adj))
  g=T/'surface'/s[2:];a=field(g);pr=np.fromfile(g/'parent.i32','<i4')
  assert np.array_equal(a[:,61:93],field(scene)[pr,61:93])
  xx=a[:,:3].copy();ff=a[:,61:93].copy();dd=graph(xx)
  xx.tofile(pack/'dense.xyz');ff.tofile(pack/'dense.f');addr[pr].astype('<i4').tofile(pack/'dense.parent')
  results.append(fit('dense',s,xx,ff,dd))
 print('verified',s,results[0]['max_dt'],results[0]['max_de'],flush=True)
 put(dest,results)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 cases=sorted(p.name for p in (N/'current').iterdir())
 with ProcessPoolExecutor(max_workers=3)as pool:list(pool.map(run,cases))
