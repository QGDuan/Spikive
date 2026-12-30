"""Cross-camera proposal ranking, no test image, annotation, target size, or category.
A training example is (a sampled Gaussian seed, a camera, a candidate).
The label is a visibility-weighted Dice on the same 3D IDs in OTHER training cameras.
"""
from base8 import *
from scipy import sparse
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
FEATURES=['member','winner','visibility','quality','surface','local_fraction','local_density',
 'log_mass','relative_mass','concentration','cosine','squared_error','scatter','distance_baseline','support','valid_feature']
def sample_seeds(z,num=2048):
 f=z.f;rng=np.random.default_rng(809)
 result=list(rng.choice(z.n,num//2,replace=False))
 for v,n in enumerate(np.bincount(rng.integers(15,size=num//2),minlength=15)):
  ix=np.flatnonzero((f.c[v]>0)&(f.winner[v]>0))
  if len(ix)==0:continue
  sort=ix[np.argsort(f.winner[v,ix])]
  first=np.r_[0,np.where(np.diff(f.winner[v,sort])!=0)[0]+1,len(ix)]
  k=rng.integers(len(first)-1,size=n)
  result.extend(sort[rng.integers(first[k],first[k+1])])
 return np.unique(result).astype('i4')
def calibration(z,columns):
 # A common set of area probes for all proposals, stratified by camera only via visibility.
 # Sparse membership product counts both sides over their intersection of visible 3D points.
 f=z.f
 rng=np.random.default_rng(108)
 ids=rng.choice(z.n,min(z.n,65536),replace=False)
 cams=f.c[:,ids].astype('f4')/255.
 chunks=[]
 for v,(idx,bits,_) in enumerate(f.views):
  last=f.offset[v+1] if v<14 else len(f.mass);w=last-f.offset[v]
  mat=sparse.csr_matrix(np.unpackbits(bits,axis=1,count=w-1))
  mat=mat[idx[ids]].multiply(cams[v,:,None]).tocsr()
  chunks+=[sparse.csr_matrix((len(ids),1),dtype='f4'),mat]
 A=sparse.hstack(chunks,format='csr',dtype='f4')
 # Compute only actually queried columns against possible training targets.
 # Sparse projection preserves indices and exact summation order.
 good=np.zeros(A.shape[1],bool)
 for v in range(15):good[np.unique(f.winner[v])+f.offset[v]]=True
 chosen=np.zeros_like(good);chosen[columns]=True
 def thin(mask):
  vals=A.copy()
  vals.data[~mask[vals.indices]]=0
  vals.eliminate_zeros()
  return vals
 if os.getenv('GSN8_BLOCKED')=='1':
  from dice8 import Gram
  return Gram(A,chosen,good),A.T@cams.T.copy()
 overlap=(thin(chosen).T@thin(good)).tocsr()
 overlap.sort_indices()
 return overlap,A.T@cams.T.copy()
def candidate(z,seeds):
 s=z.f;m=len(seeds)
 pairs=[];weight=[]
 for i,x in enumerate(seeds):
  edges=s.edges[s.row[x]:s.row[x+1]]
  ids=edges>>12
  pairs.extend([(i,x)]+[(i,y)for y in ids])
  weight.extend([1.]+list((edges&4095)/4095.*np.maximum(0,s.f[ids]@s.f[x])))
 index,ids=np.asarray(pairs,'i4').T
 # All incident proposals at the seed (including non-winners), plus the
 # immediate neighbors' winners. No proposal from other cameras is an input.
 prefix=np.arange(15)[None,:]+(index[:,None]*15)
 vis=s.c[:,ids].T/255.;support=vis*np.asarray(weight)[:,None]
 total=np.zeros((m*15,))
 np.add.at(total,prefix.ravel(),support.ravel())
 keys=s.winner[:,ids].T
 valid=(keys!=0)&(support>0)
 packed=[prefix[valid]*65536+keys[valid]]
 for v,(loc,bits,_)in enumerate(s.views):
  si,bit=np.nonzero(np.unpackbits(bits[loc[seeds]],axis=1))
  packed.append((15*si+v)*65536+bit+1)
 encoded,inv=np.unique(np.concatenate(packed),return_inverse=True)
 inc=np.bincount(inv[:len(packed[0])],weights=support[valid],minlength=len(encoded))
 group,label=np.divmod(encoded,65536)
 i,v=np.divmod(group,15)
 cam=s.c[:,seeds].T/255.
 col=s.offset[v]+label
 yes=(cam[i,v]>0)&(s.mass[col]>0)&(s.quality[col]>0)
 i,v,group,label,col,inc=[val[yes]for val in (i,v,group,label,col,inc)]
 # Remove near-duplicates in a camera by retaining the highest quality
 # member per factor-of-two mass interval, plus every supported winner.
 scales=np.floor(np.log2(s.mass[col])).astype('i8')
 rank=np.lexsort((label,-s.quality[col],scales,group))
 top=rank[np.r_[True,(np.diff(group[rank])!=0)|(np.diff(scales[rank])!=0)]] if len(rank)else rank
 keep=(inc>0);keep[top]=True
 i,v,group,label,col,inc=[val[keep]for val in (i,v,group,label,col,inc)]
 member=np.zeros(len(i),float)
 for q,(loc,bits,_)in enumerate(s.views):
  take=np.flatnonzero(v==q);bit=label[take]-1
  member[take]=(bits[loc[seeds[i[take]]],bit>>3]>>(7-(bit&7)))&1
 a=seeds[i];feat=s.f[a];vis=cam[i,v];q=s.quality[col];mass=s.mass[col]
 vk=s.winner[v,a];base=s.mass[s.offset[v]+vk]
 exc=member*vis
 mu=(s.sums[col]-exc[:,None]*feat)/(1.+mass-exc).clip(min=1.)[:,None]
 sq=np.square(mu).sum(1)
 cos=(mu*feat).sum(1)
 x=np.stack([member,label==vk,vis,q,z.surface[a,v]/255.,inc/total[group].clip(min=1e-12),
  np.log1p(total[group]),np.log1p(mass),np.log((1.+mass)/(1.+base)),np.sqrt(sq),cos,
  np.square(mu-feat).sum(1),np.log((1.-sq).clip(1e-6,1.)),np.square(feat-s.background).sum(1)/s.variance,
  np.log1p(inc),np.square(feat).sum(1)],axis=1).astype('f4')
 assert x.shape==(len(i),16) and np.isfinite(x).all()
 return x,i,v,label,col
def examples(z,path):
 seeds=sample_seeds(z)
 s=z.f
 batches=[(b,candidate(z,b))for b in np.array_split(seeds,16)]
 A,sums=calibration(z,np.unique(np.concatenate([c[-1] for b,c in batches])))
 rows=[]
 for batch,(x,i,v,label,col)in batches:
  # Hold out camera j from the proposal features for camera v. Same physical
  # seeds, disjoint target camera indices. No pre-scored query coordinates.
  a=batch[i];other=np.arange(15)[None,:]
  winners=s.winner[:,a].T;w=s.offset[None,:]+winners
  c=s.c[:,a].T/255.*s.quality[w]*(other!=v[:,None])*(winners>0)
  both=np.asarray(A[np.repeat(col,15),w.ravel()]).reshape(w.shape)
  left=sums[col];right=sums[w,v[:,None]]
  c*=((left>0)&(right>0))
  dice=(2*both/(left+right).clip(min=1.e-8)).clip(0,1)
  keep=c.sum(1)>0
  y=(dice*c).sum(1)/c.sum(1).clip(min=1.e-8)
  rows.append((x[keep],y[keep],a[keep]))
 x,y,src=[np.concatenate(c)for c in zip(*rows)]
 val=src%8==0
 np.savez(path/f'cand_{z.sc}.npz',x=x,y=y.astype('f4'),val=val)
 print(z.sc,'candidates',x.shape,round(y.mean(),3),len(np.unique(src)),flush=True)
def train(path,dest):
 arr=[np.load(path/f'cand_{s}.npz') for s in plan]
 x,y,val=[torch.from_numpy(np.concatenate([a[k]for a in arr]))for k in ('x','y','val')]
 torch.manual_seed(803);torch.set_num_threads(2)
 mean=x[~val].mean(0);std=x[~val].std(0).clamp(min=1e-4)
 xx=(x-mean)/std
 net=nn.Sequential(nn.Linear(16,16),nn.ReLU(),nn.Linear(16,1))
 opt=torch.optim.AdamW(net.parameters(),lr=.009)
 tr=torch.where(~val)[0];va=torch.where(val)[0];history=[];best=1.e9
 for epoch in range(20):
  opt.param_groups[0]['lr']=.009*(1.-epoch/20.)
  for idx in tr[torch.randperm(len(tr))].split(4096):
   loss=bce(net(xx[idx])[:,0],y[idx])
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  with torch.no_grad():
   a=net(xx[va])[:,0];metric=float(bce(a,y[va]));history.append([epoch+1,metric])
   if metric>=best:continue
   best=metric
   # Export standardization explicitly to preserve near-constant columns.
   par=torch.cat([mean,std,net[0].bias,net[0].weight.T.flatten(),net[2].weight.flatten(),net[2].bias]).numpy().astype('<f4')
   par.tofile(dest/'selector.bin')
   cfg=dict(features=FEATURES,epoch=epoch+1,ntrain=len(tr),nval=len(va),bce=metric,
            constant_bce=float(bce(torch.full_like(a,torch.logit(y[tr].mean()).item()),y[va])),
            brier=float(torch.square(a.sigmoid()-y[va]).mean()),sha256=j.digest(par))
 cfg['history']=history
 (dest/'selector.json').write_text(json.dumps(cfg,indent=1))
 print('selector',best,cfg['constant_bce'],flush=True)
class Selector:
 def __init__(self,z,dest):
  self.z=z
  p=np.fromfile(dest/'selector.bin','<f4')
  assert len(p)==321 and np.isfinite(p).all()
  self.m,self.std,self.b,self.w,self.out,self.bias=p[:16],p[16:32],p[32:48],p[48:304].reshape(16,16),p[304:320],p[320]
 def __call__(self,seeds):
  if len(seeds)>128:
   a=[self(batch)for batch in np.array_split(seeds,(len(seeds)+127)//128)]
   return tuple(np.concatenate(x)for x in zip(*a))
  seeds=np.maximum(0,np.asarray(seeds))
  x,i,v,labels,col=candidate(self.z,seeds)
  pred=np.maximum(((x-self.m)/self.std)@self.w+self.b,0)@self.out+self.bias
  prob=1./(1.+np.exp(-pred.astype('f8').clip(-60,60)))
  g=i*15+v;unique=np.full(len(seeds)*15,-np.inf)
  np.maximum.at(unique,g,prob)
  ix=np.flatnonzero(prob==unique[g])
  keep=ix[np.r_[True,np.diff(g[ix])!=0]] if len(ix)else ix
  s=self.z.f;winner=np.ascontiguousarray(s.winner[:,seeds].T,'u4');a=np.zeros_like(winner,'f4')
  r=(i[keep],v[keep]);winner[r]=labels[keep];a[r]=prob[keep]*(s.c[:,seeds].T[r]/255.)*s.quality[col[keep]]
  return winner,a
