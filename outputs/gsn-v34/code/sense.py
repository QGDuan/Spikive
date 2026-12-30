"""Reobserve the raw SAM2 lookup itself, at the original training K for each view.
A neuron owns the strongest visible fragment of any of its split children.
No held image, prompt, mask, teacher other than SAM2 or learnable threshold."""
from predict34 import *
import ctypes as ct
rawdir=c.Z/'extended/raw'
lib=ct.CDLL(str(rawdir/'optics/work/peak.so'))
lib.peaks.argtypes=[ct.c_int,ct.c_void_p,ct.c_int]+[ct.c_void_p]*5
lib.peaks.restype=None
def build(tag,arm):
 s=tag[2:];d=N/'current'/tag if arm=='old' else T/'surface'/s
 src=N/'runtime/maps'/s
 out=H/'observed'/arm/tag
 if (out/'done.json').exists():return
 start=time.monotonic();conf=c.load(src/'camera.json');m=c.load(d/'sam2.json')
 views=conf['train'];k=len(views);assert 8<=k<=15
 check=c.load(N/'current'/tag/'input.json')
 assert set(views)<=set(check['train'])and not set(views)&set(check['held']+check['unused'])
 cams=[conf['cameras'][str(i)]for i in views]
 mat=np.array([q['R']+q['T']+q['K']for q in cams],'f8')
 size=np.array([q['size']for q in cams],'i4')
 n=m['n']
 assert c.digest(d/'sam2.ply')==m['ply_sha']
 cloud=np.memmap(d/'sam2.ply',mode='r',dtype='f4',offset=m['header'],shape=(n,110))
 geo=np.ascontiguousarray(np.column_stack((cloud[:,:3],cloud[:,54:61])))
 parent=address(tag)[0]
 if arm!='old':parent=parent[np.fromfile(d/'parent.i32','<i4')]
 m0=int(parent.max())+1
 assert len(parent)==n and np.bincount(parent,minlength=m0).min()>0
 xy=np.full((k,n,2),-1,'i2');peak=np.zeros((k,n),'f4');hits=np.zeros(k,'i8')
 lib.peaks(n,geo.ctypes.data,k,*(a.ctypes.data for a in (mat,size,xy,peak,hits)))
 assert np.isfinite(peak).all()and (peak>=0).all()
 obs=np.full((m0,15),-1,dtype='i4');maxima=np.zeros_like(obs,dtype='f4')
 hashes=[]
 for j,(view,cam) in enumerate(zip(views,cams)):
  token=rawdir/f'tokens/sam2/{tag}_{view}.npy'
  rec=c.load(token.with_suffix('.json'))
  assert rec['feature_postprocess']=='none' and rec['rgb_sha256']==cam['rgb_sha']
  assert rec['valid_hw']==[64,64] and rec['shape']==[64,64,256]
  a=np.load(token,mmap_mode='r')
  assert a.dtype==np.float32 and c.digest(a)==rec['data_sha256']
  hashes.append(rec['data_sha256'])
  best=maxima[:,j];np.maximum.at(best,parent,peak[j])
  good=(peak[j]==best[parent])&(peak[j]>0)
  rows=np.flatnonzero(good);i=parent[rows]
  x,y=xy[j,rows].T;w,h=size[j]
  assert (x>=0).all()and (y>=0).all()
  ix=np.floor((x.astype('f8')+.5)*64/w).astype('i4')
  iy=np.floor((y.astype('f8')+.5)*64/h).astype('i4')
  obs[i,j]=j*4096+64*iy+ix
 key=obs[np.arange(m0),np.argmax(maxima,1)]
 flags=(obs>=0)@(1<<np.arange(15,dtype='i4'))
 assert ((flags==0)==(key==-1)).all()
 out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'table.npz',obs=obs,flags=flags,strong=key)
 z=dict(scene=tag,arm=arm,seconds=time.monotonic()-start,n=n,n0=m0,geometry=c.digest(geo),parent=c.digest(parent),camera=c.digest(mat),
  hits=hits.tolist(),views=views,raw=hashes,observed=int((obs>=0).sum()),empty=int((flags==0).sum()),sha=c.digest(out/'table.npz'))
 (out/'tmp').write_text(json.dumps(z,indent=1));(out/'tmp').replace(out/'done.json')
 print(s,arm,n,z['empty'],round(z['seconds'],2),flush=True)
if __name__=='__main__':
 todo=(H/'code/targets.txt').read_text().split()
 for s in todo:build('d_'+s,'old')
 while todo:
  for s in todo.copy():
   if not (T/'surface'/s/'done.json').exists():continue
   build('d_'+s,'surface');todo.remove(s)
  if todo:time.sleep(4)
