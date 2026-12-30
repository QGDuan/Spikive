"""Change the reach of the four long synapses, keeping 16 distinct incoming sources."""
from radial_base import *
def build(pair):
 s,t=pair;tag=s+'_'+t;h=graph(tag,'Radius');x=xyz_of(s,t);out=h.copy()
 for r in np.array_split(np.arange(len(h)),1+len(h)//16384):
  for k in range(12,16):
   stage=h[r,k];end=h[stage]
   # The farthest new point at distance two hops through this relay.
   keep=((end!=r[:,None])&(~(h[r,None,:]==end[:,:,None]).any(-1))&
         (~(out[r,None,12:k]==end[:,:,None]).any(-1)))
   d=((x[r,None]-x[end])**2).sum(-1)
   idx=np.where(keep,d,-1.).argmax(1)
   out[r,k]=np.where(keep.any(1),end[np.arange(len(r)),idx],stage)
 assert not (out==np.arange(len(out))[:,None]).any()
 assert (np.diff(np.sort(out,axis=1),axis=-1)>0).all()
 np.save(Y/f'graph/{tag}.npy',out)
 def radii(g):return np.median(np.linalg.norm(x[:,None]-x[g[:,12:]],axis=-1),axis=0).tolist()
 d=dict(tag=tag,sha=sha(out),new=int((out!=h).sum()),total=4*len(x),d1=radii(h),d2=radii(out))
 print(d['tag'],d['new'],flush=True);return d
if __name__=='__main__':
 with ProcessPoolExecutor(6)as pool:save(Y/'metrics/skip.json',list(pool.map(build,TAGS)))
