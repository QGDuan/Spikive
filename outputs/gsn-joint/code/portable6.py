"""Browser deployment: preserve all gate inputs and ordering. Quantize display RGB only."""
from joint6 import *
from click5 import vertices,graph_files
from render6_apply import apply
import struct,zlib,time
DEST=TMP/'packed'
def encode(sc):
 from collections import OrderedDict
 z=Decoder(sc);p=z.p;f=z.f;n=z.n
 buf=bytearray();metadata={}
 def add(name,x,transpose=False):
  x=np.ascontiguousarray(x)
  assert x.dtype.str in ('<u4','<i4','<f4','<f8','|u1','<u2')
  y=x.ravel()
  metadata[name]=[len(buf),x.dtype.str,len(y),int(transpose)]
  buf.extend((y.view('u1').reshape(-1,x.itemsize).T if transpose else y).tobytes())
 add('param',z.params['joint'])
 add('stats',np.r_[f.background,f.variance,f.rank].astype('<f8'))
 add('window',p.model[0]);add('surface',z.surface.T)
 add('mass',f.mass,True);add('sums',f.sums,True)
 feat,ix=np.unique(f.f.view('V128').ravel(),return_inverse=True)
 assert len(feat)<65536
 add('dictionary',feat.view('f4'),True);add('features',ix.astype('<u2'),True)
 add('tokens',np.frombuffer(p.buf,'u1'))
 for key,g in [('relay',p.remote),('local',p.graph)]:
  deg=np.diff(g[2:n+3]);add(key+'Degree',deg.astype('u1')if max(deg)<256 else deg.astype('<u2'))
  assert max(deg)<65536
  e=g[n+3:]
  add(key+'Weight',(e&4095).astype('<u2'),True);add(key+'To',e>>12,True)
 with graph_files('relief',sc,archive=True,picks_only=True)as path:
  for h in sorted((path/'obs').glob('pick*.npz')):
   with np.load(h)as r:add(h.stem,r['ids'].astype('<i4'),True)
 points,_=vertices(sc,'shared','relief');apply(sc,points)
 add('xyz',points[:,:3],True)
 # All three channels of calibrated zeroth-order SH. SH1 directional correction in the renderer report.
 add('rgb',np.rint(255*(.5+.28209479177387814*points[:,6:9])).clip(0,255).astype('u1').T)
 pack=zlib.compress(buf,6)
 size=6*1024*1024;chunks=[]
 for i in range(0,len(pack),size):
  key=f'{sc}-{digest(pack)[:12]}-{i//size}.bin'
  chunk=pack[i:i+size];(DEST/key).write_bytes(chunk);chunks.append(key)
 spec=dict(n=n,raw=len(buf),packed=len(pack),sha=digest(pack),parts=chunks,map=metadata)
 (DEST/(sc+'.json')).write_text(json.dumps(spec))
 print(sc,n,len(buf),len(pack),len(feat),flush=True)
if __name__=='__main__':
 DEST.mkdir(exist_ok=True,parents=True)
 for s in sys.argv[1:] or SCENES:encode(s)
