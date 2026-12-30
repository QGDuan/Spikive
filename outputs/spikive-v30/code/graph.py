"""A fixed fan-out, radius derived from each visible token footprint. No evaluation cameras."""
from emit import *
from scipy.spatial import cKDTree
import time
B=D.parent/'spikive-v30/masked'
def go(s):
 t=time.monotonic()
 dest=V/'work/models'/s;dest.mkdir(exist_ok=True,parents=True)
 if (dest/'arcs.json').exists():return
 d=D/'coverage';m=js(d/f'ready/{s}.json');n=m['n']
 a=np.memmap(d/f'ply/{s}/sam2.ply','f4','r',m['header'],(n,110))
 x=a[:,:3].copy();assert sha(x)==m['xyz_sha']
 idx=np.arange(n);adj=np.memmap(d/f'eval/{s}.adj','<u4','r',0,(n,12))
 sweep=np.memmap(D/f'stride/eval/{s}.adj','<u4','r',0,(n,12))
 r=np.linalg.norm(x-x[adj[:,-1]],axis=1);r0=np.linalg.norm(x-x[sweep[:,-1]],axis=1)
 spread=2*np.exp(a[:,55:57].mean(1));cfg=js(Q/f'current/{s}/input.json')
 v=np.zeros(n);u=np.zeros(n)
 with np.load(D/f'fit/eval/rays/{s}.npz')as z:
  assert z['views'].tolist()==m['train'] and not set(m['train'])&set(cfg['held']+cfg['unused'])
  for w,j in zip(z['peak'],m['train']):
   c=cfg['cameras'][str(j)]
   pitch=np.maximum(0.,x@np.array(c['R']).reshape(3,3)[2]+c['T'][2])*np.sqrt(np.prod(c['size'])/np.prod(c['K'][:2]))/64.
   v+=pitch*w;u+=w
 seen=u>0
 v/=np.maximum(u,1e-20)
 # Fixed number of edges. The upper angular scale further adapts to the actual local sampling rate.
 v=np.maximum(r,np.where(seen,v,spread))
 tree=cKDTree(x)
 adaptive=np.empty_like(adj);direc=np.empty_like(adj)
 f=a[:,61:93].copy();assert sha(f)==m['feature_sha']
 for i in np.array_split(idx,n//6144+1):
    dis,nn=tree.query(x[i],k=97,workers=1)
    ok=nn!=i[:,None];ok[:,-1]=ok[:,:-1].sum(1)<96
    nn=nn[ok].reshape(-1,96);dis=dis[ok].reshape(-1,96)
    assert not (nn==i[:,None]).any()
    kth=np.clip((dis<=v[i,None]).sum(1),12,96)
    rows=np.arange(len(i))
    ranks=np.rint(6*(kth[:,None]/6)**(np.arange(1,7)/6)).astype(int)-1
    ranks=np.maximum(ranks,np.arange(6,12));assert (np.diff(ranks,axis=1)>0).all()
    adaptive[i,:6]=nn[:,:6];adaptive[i,6:]=nn[rows[:,None],ranks]
    direc[i,:6]=nn[:,:6]
    # One sample per disjoint annulus. Prefer agreement on the same frozen field;
    # a new direction gets priority if existing contacts point elsewhere.
    prev=np.full(len(i),5)
    for l in range(6):
       hi=ranks[:,l]
       candidates=(prev[:,None]+1+np.floor((hi-prev-1)[:,None]*np.linspace(0,1,4)).astype(int))
       cand=nn[rows[:,None],candidates];dp=x[cand]-x[i,None]
       dp/=np.maximum(np.linalg.norm(dp,axis=2,keepdims=True),1e-12)
       overlap=np.einsum('ijk,ik->ij',f[cand],f[i])
       if l==0:prior=np.zeros_like(dp[:,:1])
       far=1-np.maximum(np.matmul(dp,prior.transpose(0,2,1)).max(-1),0)**3
       merit=(1+overlap)*far
       win=merit.argmax(1)
       direc[i,6+l]=cand[rows,win]
       prior=np.concatenate((prior,dp[rows,win][:,None]),1)
       prev=hi
 stats=dict(scene=s,n=n,xyz=sha(x),feature=m['feature_sha'],seen=int(seen.sum()),angular_over_r12=np.percentile(v[seen]/np.maximum(r[seen],1e-9),[10,50,90]).tolist())
 for name,g in [('arc',adaptive),('direction',direc)]:
    assert (g!=idx[:,None]).all() and (np.diff(np.sort(g,axis=1),axis=1)>0).all()
    reach=np.linalg.norm(x-x[g[:,-1]],axis=1)
    stats[name]=dict(adj=sha(g),physical=np.median(reach).item(),relative=np.median(reach/np.maximum(1e-12,r)).item())
    g.tofile(dest/(name+'.adj'))
 stats['near']=np.median(r).item();stats['stride']=np.median(r0).item();stats['seconds']=time.monotonic()-t
 save(dest/'arcs.json',stats)
 print(s,stats['arc']['relative'],stats['seconds'],flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(6)as pool:list(pool.map(go,sorted(js(V/'metrics/masked/plan.json'),key=lambda s:-js(D/f'coverage/ready/{s}.json')['n'])))

