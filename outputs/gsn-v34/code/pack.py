"""Pack exact geometry and two inherited address vectors for the existing desktop workbench.
An inactive output folder cannot affect the running workbench."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import sys,json,zlib,time,subprocess,os,tempfile,shutil
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parents[1];O=H.parent;N=O/'gsn-v33'
T=Path((_sp_data + '/gsn-v34'))
A=O/'gsn-v32';R=H/'ray'
sys.path.insert(0,str(A/'studio/checks'))
from pack32 import bind,read,sha,filehash
manifest=(N/'ray/boot33.js').read_text()
db0=json.loads(manifest.splitlines()[0][13:-1])
def write(f,b):
 f.parent.mkdir(exist_ok=True,parents=True)
 tmp=f.with_suffix('.tmp')
 if isinstance(b,bytes):tmp.write_bytes(b)
 else:tmp.write_text((b if isinstance(b,str)else json.dumps(b,ensure_ascii=False))+'\n')
 tmp.replace(f)
def encode(arr,level=2):
 mp={};raw_size=0;enc=zlib.compressobj(level);bits=bytearray()
 for key,v in arr.items():
  x=np.ascontiguousarray(v);b=x.dtype.itemsize
  mp[key]=[raw_size,x.dtype.str,x.size,b>1];raw_size+=x.nbytes
  for plane in x.view(np.uint8).reshape(-1,b).T:bits.extend(enc.compress(plane.tobytes()))
 bits.extend(enc.flush());return mp,raw_size,bytes(bits)
def component(folder,s,buf):
 h=sha(buf);f=s+'-'+h[:16]+'.bin'
 write(H/'parts'/folder/f,buf)
 return dict(sha=h,parts=[f],kind='deflate',packed=len(buf),dir=folder+'/')
def pack(s,arm):
 t0=time.monotonic();tag='d_'+s
 src=T/arm/s;parent=T/'surface'/s;ref=N/'current'/tag
 dest=H/'parts'/tag;dest.mkdir(exist_ok=True,parents=True)
 info=read(src/'sam2.json');run=read(parent/'done.json');source=read(ref/'sam2.json')
 assert run['ref']==source['ply_sha']
 assert filehash(src/'sam2.ply')==info['ply_sha']
 assert info['xyz_sha']==read(parent/'sam2.json')['xyz_sha']
 if arm!='surface':
  # Prove that precomputed picking and optical projection scores remain valid after the linear DC solve.
  def values(folder):
   f=read(folder/'sam2.json')
   return np.memmap(folder/'sam2.ply',mode='r',offset=f['header'],dtype='<u4',shape=(f['n'],110))
  a,b=values(src),values(parent)
  assert np.array_equal(a[:,:6],b[:,:6]) and np.array_equal(a[:,9:],b[:,9:])
  assert filehash(src/'parent.i32')==filehash(parent/'parent.i32')
 proof=read(H/'qa/surface/clicks'/tag/'done.json')
 g=db0['w14'][tag];display=db0['surfaces'][tag]
 n,n0=info['n'],g['n'];assert n<1048576 and n==proof['n'] and n0==proof['n0']
 assert proof['cloud']==run['field']['cloud']
 assert read(H/'qa/features'/(s+'.json'))['feature']==info['feature_sha']
 parent=np.fromfile(src/'parent.i32','<i4')
 def addr(f):
  a=np.fromfile(ref/f,'<i4') if (ref/f).exists() else np.arange(n0,dtype='<i4')
  return a[parent]
 p=addr('surface.i32');w=addr('seed_w14.i32')
 assert min(p.min(),w.min())>=0 and max(p.max(),w.max())<n0
 assert np.bincount(p,minlength=n0).min()>0 and sha(p)==proof['surface'] and sha(w)==proof['w14']
 for a,f in [(p,'surface.i32'),(w,'seed_w14.i32')]:write(dest/f,a.tobytes())
 block=p.tobytes() if np.array_equal(p,w) else p.tobytes()+(p^w).tobytes()
 tbl=component('parents33',tag,zlib.compress(block,2));tbl.update(n=n,raw=len(block),format='row-i32' if len(block)==4*n else 'row-xor-i32')
 geom,sig=bind(src/'sam2.ply')
 assert sig['geometrySha']==info['geometry_sha'] and sig['xyzSha']==info['xyz_sha']
 poses=db0['catalog'][tag]
 with tempfile.TemporaryDirectory(dir=H/'work')as d:
  d=Path(d);write(d/'cameras.json',poses)
  for k in ['xyz','tangent']:geom[k].tofile(d/f'{k}.f32')
  geom['opacity'].tofile(d/'opacity.u8')
  for f in ('w10splat.js','geometry28.js'):
   assert filehash(A/'studio/ray'/f)==filehash(N/'ray'/f)
  subprocess.run(['node',A/'studio/checks/project.cjs',d],check=True)
  picks={}
  for c in poses:
   i=c['view'];u,v=c['size'];a=np.fromfile(d/f'{i}.i32','<i4').reshape(v,u)
   assert a.min()>=-1 and a.max()<n
   geom[f'pick{i}']=a;picks[i]=dict(sha=sha(a),width=u,height=v,empty=int((a<0).sum()))
  checks=0;diff=[]
  for k,value in proof['new'].items():
   for point,hit in zip(value['points'],value['hits']):
    if 'pick'+str(point['src']) not in geom:continue
    arr=geom['pick'+str(point['src'])];a=int(arr[point['y'],point['x']])
    checks+=1
    if hit!=a:diff.append([k,point['q'],hit,a])
 mp,size,buf=encode(geom)
 assert size<256000000
 dense='parentSha'in display
 m=dict(display,**{}) 
 m.update(component('data33',tag,buf))
 m.update(n=n,n0=n0,raw=size,map=mp,xyzSha=sig['xyzSha'],geometrySha=sig['geometrySha'],
  parentSha=sha(p),w14Sha=sha(w),parentTable=tbl,unusedParents=0,parentXYZ=g['xyzSha'],
  checkpoint='refit',trainViews=len(run['train']),referenceViews=len(poses),steps=run['steps']+display.get('steps',0),
  totalSteps=(16000 if dense else 8000)+run['steps'],appearance=arm)
 write(dest/'proof.json',dict(sha=info['ply_sha'],arm=arm,scene=tag,pack=m,optical=sig,checks=checks,diff=diff,picks=picks))
 print(tag,arm,n,checks,len(diff),round(len(buf)*1.e-6,1),round(time.monotonic()-t0,1),flush=True)
if __name__=='__main__':
 for s in sys.argv[2:]:pack(s,sys.argv[1])
