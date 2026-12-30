"""Cut14. Replace stimuli-derived addresses and response learning. Do not load legacy response or prompt artifacts."""
from common import *
from scipy.sparse import csr_matrix
from concurrent.futures import ProcessPoolExecutor
K=2048
def dot(a,b):return np.einsum('ij,ij->i',a,b)

def address(x,f,valid):
 # An index only. Read actual frozen channels as stored. No segmentation/tree fit or prototype assignment.
 # Morton key of empirical-rank XYZ. First three appearance bits preserve the sign of the first 3 channels.
 ids=np.flatnonzero(valid);l=len(ids);assert l>=K
 k=np.zeros(l,dtype=np.uint64)
 g=np.empty((l,3),dtype=np.uint64)
 for a in range(3):
  order=np.argsort(x[ids,a],kind='stable')
  g[order,a]=(np.arange(l,dtype=np.uint64)<<20)//l
 for bit in range(19,-1,-1):
  for a in range(3):
   k=(k<<1)|((g[:,a]>>bit)&1)
   if bit==19:k=(k<<1)|(f[ids,a]>=0).astype(np.uint64)
 c=np.zeros(len(x),dtype='<u2')
 c[ids[np.argsort(k,kind='stable')]]=1+np.arange(l,dtype=np.int64)*(K-1)//l
 assert np.array_equal(valid,c>0)
 return c
def response(f,adj,valid,c):
 # Unlabelled local-vs-random cosine scale computed with the same hash and bins as the worker.
 ids=np.flatnonzero(valid);h=(ids*2654435761)&0xffffffff;j=adj[ids,h%12];r=h%len(f)
 def hist(k,a):
  d=dot(f[ids[a]],f[k[a]]).clip(-1,1)
  return np.histogram(d,256,(-1,1))[0]/len(d)
 near=hist(j,valid[j]);null=hist(r,valid[r]&(r!=ids))
 T=(np.argmax(np.cumsum((null-near)[128:]))+129)/128-1
 if T>=1:T=.85
 # Re-estimate occupancy and the symmetric physical contact matrix from this one field.
 H=csr_matrix((np.ones(len(f),'f4'),(c,np.arange(len(f)))),shape=(K,len(f)))
 F=H@f;F/=np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1.e-9);F[0]=0
 i=np.repeat(c.astype('i4'),12);j=c[adj.reshape(-1)].astype('i4')
 V=np.bincount(i*K+j,minlength=K*K).astype('f4').reshape(K,K)
 V+=V.T.copy();np.fill_diagonal(V,0);V[0]=0;V[:,0]=0
 width=max(.01,1.-float(T));cos=F@F.T;dist=np.maximum(1.-cos,0.)
 # Unchanged F24 physical diffusion frequencies (8 and 24), evaluated directly in the W14 address space.
 def transition(a):
  M=V*np.exp(np.maximum((-a/width)*dist,-23.))
  M/=np.maximum(M.sum(1,keepdims=True),1.e-8);M.flat[::K+1]+=1.
  return M*.5
 G=transition(0.);x=F
 for _ in range(8):x=G@x
 spread=np.maximum(1.-dot(x,F),1.e-3).clip(.01*width,5.*width)
 L=transition(4.)
 for _ in range(3):L=L@L
 H24=(L@L)@L
 p=H24.T.copy();p/=np.maximum(p.max(1,keepdims=True),1.e-8)
 logit=np.log(np.maximum(p,1.e-9))+4.-2.*dist/spread[:,None]
 w=1./(1.+np.exp(-np.maximum(logit,-40.)))
 np.fill_diagonal(w,1.);w[0]=0;w[:,0]=0
 assert np.isfinite(w).all()
 return np.rint(255*w).astype('u1'),float(T)
def fit(s):
 t=time.monotonic();x,f,g=graph(s);valid=dot(f,f)>.5
 codes=address(x,f,valid);W,T=response(f,g,valid,codes)
 assert np.array_equal(codes>0,valid)and len(np.unique(codes[codes>0]))==K-1
 for ext,arr in [('idx',codes),('aff',W)]:arr.tofile(R/f'synapse/{s}.{ext}')
 path1=P/f'time12/{s}_sam2.json';path2=P/f'end14/{s}_sam2.json'
 assert js(path2)['feature']==sha(f)and js(path2)['adj']==sha(g)
 info=dict(scene=s,n=len(f),teacher='sam2',feature_sha=sha(f),xyz_sha=sha(x),adj_sha=sha(g),n_valid=int(valid.sum()),codes=sha(codes),W=sha(W),time=sha_file(path1),end=sha_file(path2),T=T,density=float((W>0).mean()),near_effective=float((W[codes[:,None],codes[g]]>127).mean()),numerical_elements=K*K,seconds=time.monotonic()-t)
 save(P/f'weights/{s}.json',info);print(s,info['n'],info['n_valid'],info['T'],round(info['density'],4),round(info['near_effective'],4),round(info['seconds'],3),flush=True)
 return sha_file(P/f'weights/{s}.json')
if __name__=='__main__':
 assert not (P/'locked.json').exists()
 with ProcessPoolExecutor(4)as pool:results=list(pool.map(fit,SCENES))
 save(P/'locked.json',dict(models=dict(zip(SCENES,results)),code={p:sha_file(P/p)for p in ['common.py','gates.py','learn.py']},upstream=js(P/'gates.json')['code'],worker=sha_file(O/'gsn-v34/ray/worker29.js'),dataset=H.name))
