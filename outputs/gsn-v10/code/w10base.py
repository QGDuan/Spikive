"""Asset codecs shared by renderer, graph and frozen teacher packages."""
import csv,sys,struct,hashlib,math,zlib,time,os,io,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import export8 as E
V=Path(__file__).resolve().parents[1]
N=V.parent/'gsn-v9'
T=Path(os.environ.get('W10_TMP','/dev/shm/gsn10/ray'))
NET=Path(os.environ.get('W10_NET','/dev/shm/gsn10/general/net'))
SCENES=['scan97','scan24','garden','horse','truck','room','lounge','bonsai']
TEACHERS=['sam1','sam2','dinov3','radio']
cams=json.loads((V/'ray/cameras9.json').read_text())
def sha(b):return hashlib.sha256(b if isinstance(b,bytes)else np.ascontiguousarray(b)).hexdigest()
def write(name,rows):
 with open(V/'metrics'/(name+'.csv'),'w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(sc,source):
 if source=='v8':return E.restore(sc,'rgb')[1]
 import r10_pack as R
 return R.restore(sc,{'safe':'safe_rgb','warm':'warm','rgb':'rgb'}[source])[1]
def morton(xyz):
 lo,hi=np.percentile(xyz,[.2,99.8],axis=0)
 x=(np.clip((xyz-lo)/(hi-lo),0.,1.)*(2**20-1)).astype('uint64')
 k=np.zeros(len(x),'uint64')
 for i in range(20):
  for j in range(3):k|=((x[:,j]>>i)&1)<<(3*i+j)
 return np.argsort(k,kind='stable').astype('u4')
def order(sc):
 p=T/f'{sc}-order.npy'
 if not p.exists():
  xyz=load(sc,'v8')[:,:3];v=morton(xyz)
  tmp=p.with_suffix(f'.{os.getpid()}.npy');np.save(tmp,v);tmp.replace(p)
 return np.load(p)
class Pack:
 def __init__(self):
  self.buf=bytearray();self.map={}
 def add(self,name,a):
  x=np.ascontiguousarray(a).ravel()
  t=x.dtype.str
  if t=='<f2':t='<u2'
  assert t in ('<f4','<f8','|u1','<u2','<u4','<i4','<i2','|i1'),t
  self.map[name]=[len(self.buf),t,len(x),int(x.itemsize>1)]
  self.buf.extend(x.view('u1').reshape(-1,x.itemsize).T.tobytes())
 def save(self,n,folder,tag,level=6):
  pack=zlib.compress(self.buf,level)
  digest=sha(pack)
  parts=[];size=6*2**20;folder.mkdir(exist_ok=True,parents=True)
  for i in range(0,len(pack),size):
   leaf=f'{tag}-{digest[:12]}-{i//size}.bin'
   (folder/leaf).write_bytes(pack[i:i+size]);parts.append(leaf)
  (folder/f'{tag}.json').write_text(json.dumps(dict(n=n,raw=len(self.buf),packed=len(pack),sha=digest,map=self.map,parts=parts,kind='deflate')))
  return len(pack)
def unpack(folder,tag):
 meta=json.loads((folder/(tag+'.json')).read_text())
 buf=zlib.decompress(b''.join((folder/k).read_bytes()for k in meta['parts']))
 assert len(buf)==meta['raw']
 out={}
 for key,(off,t,n,tr)in meta['map'].items():
  size=np.dtype(t).itemsize;x=np.frombuffer(buf,'u1',n*size,off)
  if tr:x=x.reshape(size,n).T.copy()
  out[key]=x.view(np.dtype(t)).reshape(-1)
 return meta['n'],out
def zz(v):return ((v.astype('i4')<<1)^(v.astype('i4')>>31)).astype('u4')
def test(sc):
 a=order(sc);n=len(a);inv=np.argsort(a).astype('i4')
 with np.load(NET/sc/'geo.npz')as x:
  c=x['c'][:,a];surface=x['surface'][:,a]
  d=zz(inv[x['adj'][a]]-np.arange(n)[:,None])
 def size(x):
  b=np.ascontiguousarray(x).ravel()
  return len(zlib.compress(b.view('u1').reshape(-1,b.itemsize).T.tobytes(),5))
 row=dict(scene=sc,n=n,perm=size(a),c=size(c),surface=size(surface),geo=size(d),geo2=size(d.T))
 for t in TEACHERS:
  path=NET/sc/(t+'.npz')
  if not path.exists():continue
  with np.load(path)as x:
   label=x['label'][:,a];vals=label[c>0];assert np.all(label[c==0]==0)
   row[t+'0']=size(label);row[t+'1']=size(vals)
   row[t+'2']=sum(size(x['dict'+str(j)])+size(x['quality'+str(j)])for j in range(15))
 print(row,flush=True);return row
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=3) as pool:
  rows=list(pool.map(test,SCENES))
 print('total', {k:sum(r.get(k,0)for r in rows)for k in rows[0]if k!='scene'})
