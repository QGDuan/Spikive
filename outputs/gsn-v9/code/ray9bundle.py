from ray9pack import *
from concurrent.futures import ProcessPoolExecutor
import os,time

def unpack2(folder,tag):
 spec=json.loads((folder/(tag+'.json')).read_text())
 buf=zlib.decompress(b''.join((folder/k).read_bytes()for k in spec['parts']))
 assert len(buf)==spec['raw']
 out={}
 for key,(off,t,n,tr)in spec['map'].items():
  size=np.dtype(t).itemsize;x=np.frombuffer(buf,'u1',n*size,off)
  if tr:x=x.reshape(size,n).T.copy()
  out[key]=x.view(np.dtype(t)).reshape(-1)
 return spec['n'],out
def bundle(sc):
 path=T/'vec';store=T/'packed'
 while not(path/(sc+'-radio.json')).exists():time.sleep(1)
 n,ref=unpack2(path,sc+'-sam1')
 # Store per-pixel changes to V8 scenes, shared reference delta then teacher-specific delta.
 shared=Enc()
 for k,x in ref.items():
  if k.startswith('pick'):shared.add(k,x)
 stats=dict(rays=shared.save(n,store,sc+'-pick'))
 levels=list(map(int,sys.argv[1:])) if sys.argv[1:]else [9]*4
 for t,l in zip(TEACHERS,levels):
  tag=sc+'-'+t
  while not(path/(tag+'.json')).exists():time.sleep(1)
  _,data=unpack2(path,tag)
  f=Enc()
  for k,x in data.items():
   if k.startswith('pick'):
    if t!='sam1':f.add(k,x^ref[k])
   elif k=='books':f.add(k,x.reshape(-1,256,32)[:l].astype('f2'))
   elif k=='codes':f.add(k,x.reshape(-1,n)[:l])
   else:f.add(k,x)
  stats[t]=f.save(n,store,tag)
 print(sc,stats,n,flush=True)
 return sum(stats.values())
def cameras():
 import click8
 cams=json.loads((D.parent/'cameras6.json').read_text())
 for sc,views in cams.items():
  c=click8.read_cameras(sc)
  for v in views:
   _,w,h,K,R,t=c[v['view']]
   assert [w,h]==v['size']
   v.update(K=K.tolist(),R=R.reshape(-1).tolist(),T=t.tolist())
 (ROOT/'ray'/'cameras9.json').write_text(json.dumps(cams,ensure_ascii=False))
if __name__=='__main__':
 cameras()
 with ProcessPoolExecutor(max_workers=2)as pool:print('bytes',sum(pool.map(bundle,SCENES)),flush=True)
