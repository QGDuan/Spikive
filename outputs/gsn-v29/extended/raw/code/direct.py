"""Exact indexed reads. Never modify, normalize, pool or fit a transformation to an encoder token."""
from base import *
def rows(s,t):
 matrices=[];hashes={};at=0;name=s+'_'+t
 with np.load(D/f'optics/map/{name}.npz',allow_pickle=False)as tab:
  views=tab['views'];xy=tab['xy'];peaks=tab['peak'];width=tab['width'];height=tab['height']
 assert list(views)==PLAN[s]['train'] and 8<=len(views)<=15
 n=xy.shape[1];market=np.full((n,15),-1,'i4')
 for k,v in enumerate(views):
  path=D/f'tokens/{t}/{s}_{v}.npy';meta=read(path.with_suffix('.json'))
  assert (meta['width'],meta['height'])==(width[k],height[k]) and meta['feature_postprocess']=='none'
  block=np.load(path,mmap_mode='r',allow_pickle=False)
  assert block.dtype==np.float32 and list(block.shape)==meta['shape'] and sha(block)==meta['data_sha256']
  assert (meta['scene'],meta['teacher'],meta['view'])==(s,t,v)
  h,w,d=block.shape;h0,w0=meta['valid_hw']
  pick=peaks[k]>0
  x,y=xy[k,pick].astype('f8').T
  ix=np.floor((x+.5)*w0/width[k]).astype('i4');iy=np.floor((y+.5)*h0/height[k]).astype('i4')
  assert (ix>=0).all()and (iy>=0).all() and (ix<w).all() and (iy<h).all()
  market[pick,k]=at+ix+w*iy
  hashes[str(v)]=meta['data_sha256'];matrices.append(block.reshape(-1,d));at+=h*w
 # Concatenation only changes memory layout: every source row is still byte-exact.
 raw=np.concatenate(matrices,axis=0);base=0
 for b,h in zip(matrices,hashes.values()):
  assert sha(raw[base:base+len(b)])==h;base+=len(b)
 assert raw.shape[0]*raw.shape[1]<2**31
 valid=((market>=0)@(1<<np.arange(15,dtype='i4'))).astype('i4')
 def best(mask):
  a=peaks.copy();a[(mask&(1<<np.arange(len(views))))==0]=0
  idx=a.argmax(0);v=market[np.arange(n),idx].copy();v[(valid&mask)==0]=-1
  return v
 return raw,market,valid,best,hashes
