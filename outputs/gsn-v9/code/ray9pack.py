"""Spatially reorder vertices for compression, retaining exact original IDs and temporal adjacency."""
from ray9data import *
import struct,hashlib,subprocess,ctypes as ct
import zstandard as zstd

def aux():
 s=T/'local.so'
 if not s.is_file():
  subprocess.run(['g++','-std=c++17','-march=native','-shared','-O3','-fPIC','-x','c++','-','-o',str(s)],input=b"""
#include<cstdint>
extern "C" void map9(int n, uint32_t*rr,uint32_t*rt,uint16_t*rw, uint32_t*lr,uint32_t*lt,uint16_t*lw,uint8_t*out) {
 for(int i=0;i<n;i++) for(int j=lr[i];j<lr[i+1];j++){
  out[j]=255;
  for(int k=rr[i];k<rr[i+1];k++)if(rt[k]==lt[j]){
   out[j]=(k-rr[i]) + (rw[k]==lw[j]?0:128);break;
  }
 }
}
""",check=True)
 lib=ct.CDLL(str(s));f=lib.map9;f.argtypes=[ct.c_int]+[ct.c_void_p]*7;f.restype=None
 return f

class Enc:
 def __init__(self):
  self.buf=bytearray();self.map={}
 def add(self,name,a):
  x=np.ascontiguousarray(a).ravel()
  t=x.dtype.str
  if t=='<f2':t='<u2'
  assert t in ('<f4','<f8','|u1','<u2','<u4','<i4','<i2','|i1'),t
  self.map[name]=[len(self.buf),t,len(x),int(x.itemsize>1)]
  self.buf.extend(x.view('u1').reshape(-1,x.itemsize).T.tobytes())
 def chunks(self,kind='deflate'):
  pack=zlib.compress(self.buf,5)if kind=='deflate'else zstd.ZstdCompressor(level=9).compress(self.buf)
  return pack
 def save(self,n,folder,tag,kind='deflate'):
  pack=self.chunks(kind)
  sha=hashlib.sha256(pack).hexdigest()
  parts=[];size=6*2**20;folder.mkdir(exist_ok=True,parents=True)
  for i in range(0,len(pack),size):
   leaf=f'{tag}-{sha[:12]}-{i//size}.bin'
   (folder/leaf).write_bytes(pack[i:i+size])
   parts.append(leaf)
  (folder/f'{tag}.json').write_text(json.dumps(dict(n=n,raw=len(self.buf),packed=len(pack),sha=sha,map=self.map,parts=parts,kind=kind)))
  return len(pack)

def common(sc):
 d=unpack(sc);n=len(d['window'])
 a=order(d).astype('u4');b=np.argsort(a).astype('u4')
 e=Enc();add=e.add
 add('order',a)
 add('window',d['window'][a]);add('surface',d['surface'].reshape(15,n)[:,a])
 add('mass',d['mass'])
 tokens=d['tokens'].copy();p=8
 for v in range(15):
  h,w,s=struct.unpack_from('<III',tokens,p);p+=12+w+h*(s+2)
  t=tokens[p:p+2*n].view('u2')[a]
  tokens[p:p+2*n]=t.view('u1').reshape(-1,2).T.ravel();p+=2*n
  tokens[p:p+n]=tokens[p:p+n][a];p+=n
 assert p==len(tokens);add('tokens',tokens)
 rrow=np.r_[np.uint32(0),np.cumsum(d['relayDegree'],dtype='u4')];lrow=np.r_[np.uint32(0),np.cumsum(d['localDegree'],dtype='u4')]
 rel,loc=d['relayTo'],d['localTo'];rw,lw=d['relayWeight'],d['localWeight']
 assert max(d['relayDegree'])<127
 links=np.empty(len(loc),'u1');aux()(n,*[x.ctypes.data for x in (rrow,rel,rw,lrow,loc,lw,links)])
 add('localLink',links);add('extra',loc[links==255])
 add('localWeight',lw[links>=128])
 for k in ('relayDegree','localDegree'):add(k,d[k])
 add('relayWeight',rw)
 delta=b[rel].astype('i4')-np.repeat(b.astype('i4'),d['relayDegree'])
 raw=((delta<<1)^(delta>>31)).astype('u4');add('relayTo',raw)
 for key in d:
  if key.startswith('pick'):add(key,d[key])
 # XY grid in blocks of 128 sorted points, bounds per block.
 import export8
 _,display=export8.restore(sc,'rgb')
 xyz=display[:,:3][a]
 rgb=np.rint(255*(.5+.28209479177387814*display[:,6:9])).clip(0,255).astype('u1').T
 corners=np.arange(0,n,128)
 lo=np.minimum.reduceat(xyz,corners);step=np.maximum(np.maximum.reduceat(xyz,corners)-lo,1e-12)/65535
 packed=np.rint((xyz-lo.repeat(128,axis=0)[:n])/step.repeat(128,axis=0)[:n]).clip(0,65535).astype('u2')
 add('xyz0',lo);add('xyz1',step);add('xyz',packed);add('rgb',rgb[:,a])
 return e,d

def stats(sc):
 e,d=common(sc);n=len(d['window'])
 tot=[]
 for k,(off,t,c,tr)in e.map.items():
  arr=e.buf[off:off+c*np.dtype(t).itemsize]
  a=len(zlib.compress(arr,6));b=len(zstd.ZstdCompressor(level=9).compress(arr));tot.append((a,b))
  print(k,len(arr),a,b,round(b/n,3),flush=True)
 print(sc,n,np.sum(tot,axis=0),np.sum(tot,axis=0)/n,flush=True)
if __name__=='__main__':
 for sc in sys.argv[1:]:stats(sc)
def process(sc):
 e,d=common(sc);n=len(d['window'])
 loc=T/'shared'
 c=e.save(n,loc,sc)
 prev=Enc()
 for k in ['stats','sums','features','dictionary']:prev.add(k,d[k])
 b=prev.save(n,loc,sc+'-live')
 np.save(T/(sc+'-order.npy'),order(d).astype('u4'))
 print('packed',sc,n,c,b,c+b,flush=True)
 return c+b
