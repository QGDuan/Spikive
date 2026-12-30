"""New gate training with the inherited topology. Compare what each feature does."""
from probe7 import *
import train6 as t
ARMS={x+'_fit':(x,x)for x in ('sam1_full','sam2_full','dinov3_pc32','radio_pc32','dinov3_full','radio_full')}
ARMS.update(sam_query=('sam1_full','dinov3_full'),dino_query=('dinov3_full','sam1_full'))
def config(z,a,b):
 q=assign(z.sc,a);rebind(z,q)
 z.receiver=f=q if b==a else assign(z.sc,b)
 if b!=a:
  z.lib.close6(z.ptr);z.ptr=None
  z.lib=j.native(width=f.shape[1]);n=len(f)
  z.ptr=z.lib.open6(z.p.remote.ctypes.data,z.p.buf,z.p.model.ctypes.data,z.surface.ctypes.data,f.ctypes.data,z.threads)
 return dict(scene=z.sc,query=a,receiver=b,query_hash=j.digest(q),semantics=j.digest(f))
def fit(m):
 a,b=ARMS[m]
 t.TMP=folder=TMP/f'refit/{m}';folder.mkdir(parents=True,exist_ok=True)
 t.MET=t.MODEL=path=ROOT/f'models/{m}';path.mkdir(parents=True,exist_ok=True)
 print('collect',m,flush=True)
 if not (folder/'fit.ok').is_file():
  for sc in plan:
   z=j.Decoder(sc,threads=4)
   meta=config(z,a,b);(path/f'surface_{sc}.json').write_text(json.dumps(meta))
   j.probe(sc,dest=folder,decoder=z)
   del z;gc.collect()
  t.fit('joint',*t.samples())
  (folder/'fit.ok').write_text(j.digest((path/'joint.bin').read_bytes()))
 params=np.fromfile(path/'joint.bin','<f4');assert j.digest(params)==(folder/'fit.ok').read_text()
 dest=TMP/'pred'/m;dest.mkdir(parents=True,exist_ok=True)
 for sc in plan:
  z=j.Decoder(sc,threads=4)
  assert config(z,a,b)==json.loads((path/f'surface_{sc}.json').read_text())
  z.params['joint']=params
  tasks=eval6.tasks(sc)
  out=z.clicks([x['seed']for x in tasks])
  write(dest/f'{sc}.csv',[dict(q,method=m,seed_id=int(arr[0])if len(arr)else -1,count=len(arr),sha=j.digest(arr),width=z.receiver.shape[1],rank=z.f.rank,variance=z.f.variance)for q,arr in zip(tasks,out)])
  np.savez(dest/f'{sc}.npz',ids=np.concatenate(out),offsets=np.r_[0,np.cumsum([len(a)for a in out])])
  del z;gc.collect()
 print('predicted',m,flush=True)
if __name__=='__main__':
 tag=sys.argv[1];ms=list(ARMS)[:4]if tag=='refit'else list(ARMS)[4:]
 for m in ms:fit(m)
 combine(ms,tag)
