"""Locked scalar loss slice, applied to public V31 historical physical IDs only. No RGB, masks or labels."""
from pathlib import Path
import sys,os,hashlib,csv,json,ctypes as ct
T=Path(__file__).resolve().parent
V=T.parents[1]/'spikive-v31'
def dfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def loadjson(p):return json.loads(p.read_bytes())
for line in (T/'locked.sha256').read_text().splitlines():
 expected,file=line.split()
 assert dfile(T/file)==expected
src=V/'judge/new-seeds.json';seeds=loadjson(src)
assert dfile(src)==loadjson(V/'receiver/predicted.json')['seed_hash']['new']==loadjson(V/'calibration/predicted.json')['seed_hash']['new']
lams={z['scene']:float(z['signed_opt'])for z in csv.DictReader((T/'loss-profile.csv').open())}
assert all(v<0 for v in lams.values())and len(lams)==28
from sample import *
clib=ct.CDLL(str(T/'phase.so')).phase
clib.argtypes=2*[ct.c_int]+5*[ct.c_void_p]+2*[ct.c_float]+2*[ct.c_void_p]
clib.restype=ct.c_int
def ptr(x):
 assert x.flags.c_contiguous and x.dtype in ('float32','int32')
 return x.ctypes.data
def play(seed,dst,W,b1,b2,amp,m):
 n=len(dst);ids=np.empty(n,np.int32);ticks=np.empty(n,np.int32)
 count=clib(n,seed,ptr(dst),ptr(W),ptr(b1),ptr(b2),ptr(amp),m['G'],m['rho'],ptr(ids),ptr(ticks))
 assert 1<=count<=n
 return ids[:count].copy(),ticks[:count].copy()
@t.inference_mode()
def simulate(s):
 d=load(s,'receiver');prev=load(s,'calibration')
 e=scene(s)
 assert d['source']==e.lock==prev['source']
 u=View(e,ALL);dst=cpu(e.g)
 m=d['models']['Receiver']['parameters'];c=prev['models']['Conditional']['parameters']
 assert m['inhibit']==0
 W=field(e,u.link,m['edge']);W0=field(e,u.link,c['edge'])
 data=defaultdict(list);records=[]
 for i,seed in enumerate(seeds[s]):
  x,ref,z=u.inputs(seed)
  vis=u.visible&u.visible[seed]
  def bias(penalty,v):
   y=current(x,ref,z,v)-penalty
   return cpu(y.masked_fill(~vis,-1000.))
  amp=cpu(t.sigmoid(x*m['emit']));old=cpu(t.sigmoid(x*c['emit']))
  # Compute the same one-sided drop on all physical rows, without camera tensors.
  adj=e.g
  valid=u.visible[adj]&(x[adj]>-2)
  h=((x[adj]-x[:,None]).relu()*valid).sum(1)/valid.sum(1).clamp_min(1)
  b=bias(0.,m);b0=bias(0.,c)
  restore=bias(0.,dict(m,b=c['b']))
  free=bias(lams[s]*h,m)
  for label,w,e1,e2,em,v in [('Conditional',W0,b0,b0,old,c),('Receiver',W,b,b,amp,m),
   ('First',W,restore,b,amp,m),('Late',W,b,restore,amp,m),
   ('Offset',W,restore,restore,amp,m),('RestoreB',W,b0,b0,amp,m),('Signed',W,free,free,amp,m)]:
   ids,ts=play(seed,dst,w,e1,e2,em,v)
   if e1 is e2:
    check=send(seed,16,dst,w,e1,em,v['G'],v['rho'])
    assert np.array_equal(ids,check['ids'])and np.array_equal(ts,check['ticks'])
   data[label].append(pack(ids,e.n))
   records.append(dict(scene=s,i=i,id=seed,arm=label,n=len(ids),first=int((ts==1).sum()),last=int(ts[-1]),hash=sha(ids),tick_hash=sha(ts)))
 assert sha(cpu(e.token))==e.lock['token']
 root=T/'work/public';root.mkdir(exist_ok=True)
 np.savez_compressed(root/f'{s}.npz',**{k:np.stack(j)for k,j in data.items()})
 print(s,len(records),t.cuda.max_memory_reserved()//2**20,flush=True)
 return records
if __name__=='__main__':
 t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(2910*2**20/t.cuda.get_device_properties(0).total_memory);t.backends.cuda.matmul.allow_tf32=False
 rows=[]
 for s in all_scenes:rows.extend(simulate(s));t.cuda.empty_cache()
 with (T/'event-public.csv').open('w')as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 files=[T/'intervene.py',T/'event-public.csv',T/'locked.sha256',*sorted((T/'work/public').glob('*.npz'))]
 save(T/'sealed.json',{str(p.relative_to(T)):dfile(p) for p in files})

