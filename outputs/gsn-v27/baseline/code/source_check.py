"""CPU cross-check of compiled Radius synapses from native SAM2 rows, no targets or query files."""
import replay as r
from replay import np,os,SCENES,X,N,B,write,read,sha,hd,pinned_files
os.sched_setaffinity(0,{7});src=r.check_src();r.init()
pinned_files(N,'raw/plan.json',['raw/code/graph.py','raw/code/rivals.py','raw/extract/extract.py'],src)
def unit(a):
 return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def audit(scene):
 key=scene+'_sam2'
 path=f'raw/graph/{key}_rivals.npy'
 pinned_files(N,'raw/plan.json',[path],src)
 rival=np.load(N/path,allow_pickle=False)
 raw,obs,flags,best,hashes=r.rr.rows(scene,'sam2')
 peak=best(32767)
 def signal(left,right):
  u,v=np.broadcast_arrays(left,right);shape=u.shape;u=u.ravel();v=v.ravel()
  common=flags[u]&flags[v];out=np.zeros(len(u),'f4');count=np.zeros(len(u),'i4')
  def transfer(pick,a,b):
   valid=(a[pick]>=0)&(b[pick]>=0)
   rows=pick[valid]
   x=raw[a[rows]]-raw[b[rows]]
   out[rows]+=np.log1p((x*x).sum(1))
   count[rows]+=1
  for k in range(15):
   transfer(np.flatnonzero(common&(1<<k)),obs[u,k],obs[v,k])
  transfer(np.flatnonzero(common==0),peak[u],peak[v])
  out[count==0]=-1.
  return (out/np.maximum(count,1)).reshape(shape)
 meta=read(N/f'radius/models/{key}_Radius.json')
 with np.load(N/f'radius/models/{key}_Radius.npz',allow_pickle=False)as z:syn=z['Radius'];opp=z['opposition']
 with np.load(N/f'raw/graph/{key}.npz',allow_pickle=False)as z:g=z['g']
 x=opp[:,:3]
 assert meta['tokens']==hashes and meta['graph']==sha(g) and meta['coordinate_sha']==sha(x)
 assert meta['sha']=={'opposition':sha(opp),'Radius':sha(syn)}
 assert sha(x)==read(B/f'metrics/selfcheck/{key}_F25.json')['xyz']
 ids=np.linspace(0,len(x)-1,num=64,dtype='i4')
 missing=np.flatnonzero(flags==0)
 if len(missing):ids=np.unique(np.r_[ids,missing[:4]])
 w0,w1=meta['methods']['Radius']['weights'][4:6]
 def node(j):
  d=signal(j[...,None],g[j])
  return (d>=0)/(1+np.exp(w1*d-w0))
 source=g[ids]
 axis=unit(x[ids,None]-x[source]);dirs=unit(x[g[source]]-x[source[:,:,None]])
 coeff=(1+(dirs*axis[:,:,None]).sum(-1).clip(-1,1))**3
 coeff/=np.maximum(coeff.sum(-1,keepdims=True),1.e-18)
 predicted=node(ids)*(coeff*node(source)).sum(-1)
 rival_distance=signal(ids[:,None],rival[ids])
 scale=np.linalg.norm(x[ids,None]-x[rival[ids]],axis=-1)
 def check(a,b):
  np.testing.assert_allclose(a,b,rtol=2e-6,atol=2e-6)
  return float(np.max(np.abs(a-b)))
 return dict(scene=scene,n=len(ids),rows=sha(ids),raw_shape=list(raw.shape),synapses=predicted.size,
             synapse_max_abs=check(predicted,syn[ids]),distance_max_abs=check(rival_distance,opp[ids,3:8]),scale_max_abs=check(scale,opp[ids,8:]))
rows=[]
for scene in SCENES:
 data=audit(scene);rows.append(data);print(data,flush=True)
write(B/'metrics/source_check.json',dict(source=src,script=hd(B/'code/source_check.py'),cases=rows))
