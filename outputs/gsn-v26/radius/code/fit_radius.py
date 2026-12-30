"""Joint sparse Gaussian SNN. Fits ten neuron coefficients, never a feature transform or mask."""
from radial_base import *
from scipy.optimize import minimize
import torch as t
import ctypes as C
lib=C.CDLL(str(D/'work/distance.so'))
ptr=C.c_void_p;integer=C.c_int
lib.calculate.argtypes=[ptr,integer,ptr,ptr,ptr,integer,ptr,ptr,integer,integer,ptr,ptr];lib.calculate.restype=integer
A=0x5555;H=0x2aaa;ALL=A|H
def device(x):return t.as_tensor(x,device='cuda').contiguous()
def normalize_direction(x):return x/t.linalg.vector_norm(x,dim=-1,keepdim=True).clamp_min(1e-12)
def zonal(x,g,ids):
 src=g[ids]
 d=normalize_direction(x[ids,None]-x[src])
 sampled=normalize_direction(x[g[src]]-x[src][:,:,None])
 z=(1+(sampled*d[:,:,None,:]).sum(-1).clamp(-1,1))**3
 return z/z.sum(-1,keepdim=True).clamp_min(1e-18)
def fit_field(s,te,method):
 tag=s+'_'+te;start=time.monotonic();t.cuda.reset_peak_memory_stats()
 raw,table,flags,best,tokenhash=rows(s,te)
 with np.load(D/f'graph/{tag}.npz')as a:q,anchors=map(device,(a['q'],a['a']))
 g=device(graph(tag,method))
 x0=xyz_of(s,te);x=device(x0)
 assert sha(x0)==read(D/f'graph/{tag}.json')['xyz'] and len(x0)==len(table)
 tokens,obs,bits=map(device,(raw,table,flags));options={h:device(best(h))for h in [A,H,ALL]}
 def measure(left,right,mask):
  dest=t.empty(right.shape,device='cuda',dtype=t.float32)
  assert right.is_contiguous()and right.dtype==t.int32
  assert left is None or (left.is_contiguous() and left.dtype==t.int32)
  nr=right.numel()//(len(left) if left is not None else len(x))
  assert lib.calculate(tokens.data_ptr(),raw.shape[1],obs.data_ptr(),bits.data_ptr(),options[mask].data_ptr(),mask,
    left.data_ptr()if left is not None else None,right.data_ptr(),nr,right.numel(),dest.data_ptr(),t.cuda.current_stream().cuda_stream)==0
  return dest
 # Even training cameras supply the neural input. Odd training cameras supply a local
 # comparison, never a group, image region, target click, address or class.
 yv=measure(q,anchors,H);evid=measure(q,anchors,A)
 edge=measure(None,g,A);full=measure(None,g,ALL)
 rid=device(np.load(D/f'graph/{tag}_rivals.npy'))
 rivals=measure(None,rid,ALL)
 rawc=measure(None,rid,A)
 scale=t.linalg.vector_norm(x[:,None]-x[rid],dim=-1)
 # log(2*r*s/(r^2+s^2)) = -log cosh(log r - log s).
 # Here r and s are Euclidean lengths, never encoder norms.
 def basis(j,seed):
  dr=t.linalg.vector_norm(x[j]-x[seed],dim=-1).double().clamp_min(1e-12)[:,None]
  t0=scale[j].double().clamp_min(1e-12)
  ok=rawc[j]>=0
  z=t.log((2*dr*t0)/(dr*dr+t0*t0))
  return z,ok,rawc[j].double().clamp_min(0.)
 def oppose(basis,width):
  z,ok,drive=basis
  a=(z*width).masked_fill(~ok,-1e80)
  return (a.softmax(-1)*drive).sum(-1)
 t.cuda.synchronize();measure_s=time.monotonic()-start
 valid=(yv.min(1).values>=0)&(evid.min(1).values>=0)&(yv[:,0]!=yv[:,1])
 an=anchors[:,0].contiguous();cn=anchors[:,1].contiguous();src=g[q]
 sa=measure(an,src,A)
 # The prefix construction only uses the evidence views, not the view providing the sign.
 rng=np.random.default_rng(260631);shape=tuple(src.shape)
 def random(*size):return device(rng.random(size,dtype='f4'))
 adv=t.linalg.vector_norm(x[q]-x[an],dim=-1)[:,None]-t.linalg.vector_norm(x[src]-x[an,None],dim=-1)
 local=t.linalg.vector_norm(x[src[:,6]]-x[q],dim=-1).clamp_min(1e-9)
 # Position and dropout alone decide which stimuli arrive. Remove the shortcut:
 # earlier training selected arrivals using the very sign it was trying to learn.
 ahead=(adv>0)&(sa>=0)&(edge[q]>=0)
 live=ahead&(random(*shape)>random(shape[0],1))
 # Sample a partial set of observed inputs, condition only on at least one nonzero pulse.
 age=(adv/local[:,None]+random(*shape)).floor().clamp(0,6)
 lag=t.where(live,age-t.where(live,age,99).min(1).values[:,None],0)
 valid&=live.any(1)
 ids=t.where(valid)[0]
 assert len(ids)>1000
 perm=device(rng.permutation(len(ids)).astype('i4'))
 a=ids[perm];val=a[::5];train=a[t.arange(len(a),device='cuda')%5!=0]
 # Compare cyclic pairs among the sixteen geometric input directions.
 # Compare both on disjoint training observations, dropping ties.
 drive=measure(q,src,H)
 def design(ix):
  j=q[ix];source=g[j];neighbor=edge[source];d=edge[j]
  rival=basis(j,an[ix])
  first=drive[ix]; second=first.roll(1,1)
  ok=(first>=0)&(second>=0)&(first!=second)&(d>=0)&(d.roll(1,1)>=0)
  cues=t.stack([d[ok],d.roll(1,1)[ok]],1).double().contiguous()
  assert len(cues)>0
  vote=(first[ok]<second[ok]).double()
  act=live[ix];angular=zonal(x,g,j)
  context=basis(source[act],an[ix,None].expand_as(source)[act])
  return (cues,t.stack([vote,1-vote],1),evid[ix,0].double(),rival,context,sa[ix][act].double(),d.double(),neighbor[act].double(),
          angular[act].double(),act,lag[ix].double(),(yv[ix,0]<yv[ix,1]).double())
 trainset=design(train);testset=design(val)
 def objective(data,v,grad=True):
  cues,votes,ds,rival,context,da,dc,di,sh,active,delay,y=data
  par=t.tensor(v,dtype=t.float64,device='cuda',requires_grad=grad)
  b,sim,sur,gain,w0,w1,rho,k0,k1,width=par.unbind()
  dr=oppose(rival,width);delta=oppose(context,width)-da
  # Scalar dendritic transduction and degree-three directional synapse, learned together.
  conduct=t.sigmoid(w0-w1*di)*(di>=0)
  w=t.zeros_like(dc).masked_scatter(active,(sh*conduct).sum(-1))*t.sigmoid(w0-w1*dc)*(dc>=0)
  send=t.zeros_like(w).masked_scatter(active,t.sigmoid(k0+k1*delta))
  m=(active*send*w*(t.stack([rho**i for i in range(7)])[delay.long()])).sum(1)
  B=b+sim*(dr-ds)-sur*ds
  U=B+gain*m/(1+m)
  loss=t.nn.functional.binary_cross_entropy_with_logits(U,y,reduction='sum')
  directional=t.nn.functional.binary_cross_entropy_with_logits(w0-w1*cues,votes)
  if grad:
   # Composite likelihood with one receiver and one direction observation per trial.
   r=(loss+directional*len(y)+.5*par.square().sum())/len(y);r.backward()
   return r.item(),par.grad.detach().cpu().numpy()
  return dict(n=len(y),n_direction=len(cues),direction=directional.item(),bce=loss.item()/len(y),frac=y.mean().item(),fire=(U>=0).double().mean().item(),
   accuracy=((U>=0)==y).double().mean().item(),bias=B.mean().item(),current=m.mean().item(),
   unreachable=(B+gain<=0).double().mean().item())
 loaded=time.monotonic();result={}
 tic=time.monotonic();leak=True;init=np.array([0.,1.,0.,1.,0.,1.,.5,0.,1.,1.])
 obj=lambda v:objective(trainset,v)
 bounds=[(None,None),(0,None),(0,None),(0,None),(None,None),(0,None),(0,int(leak)),(None,None),(0,None),(0,None)]
 fit=minimize(obj,init,method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':320,'ftol':1.e-11,'maxls':50,'gtol':1.e-9})
 assert fit.success and np.isfinite(fit.x).all(),fit
 p=fit.x;elapsed=time.monotonic()-tic
 result[method]=dict(weights=p.tolist(),train=objective(trainset,p,False),held=objective(testset,p,False),steps=int(fit.nit),elapsed=elapsed)
 if leak:
  no=p.copy();no[6]=0.
  result['Instant']=dict(weights=no.tolist(),held=objective(testset,no,False),train=objective(trainset,no,False))
  probe=np.array([.1,.8,-.1,1.2,.3,.2,.65,.2,.3,.85]);grad=obj(probe)[1];errors=[]
  for h in np.eye(10)*1e-5:errors.append(abs((obj(probe+h)[0]-obj(probe-h)[0])/2.e-5-h@grad/1e-5))
  assert max(errors)<1.e-6
 del trainset,testset
 # Compile the directional function using all training observations, without re-fitting.
 def build(p):
  node=t.sigmoid(p[4]-p[5]*full)*(full>=0)
  output=t.zeros_like(node)
  for ids in t.arange(len(x),device='cuda').split(16384):
   strength=(zonal(x,g,ids)*node[g[ids]]).sum(-1)
   output[ids]=strength*node[ids]
  return output.cpu().numpy()
 tic=time.monotonic()
 compiled=dict(opposition=t.cat([x,rivals,scale],dim=1).cpu().numpy())
 compiled[method]=build(result[method]['weights'])
 assert np.isfinite(compiled[method]).all()
 result[method]['mean_W']=float(compiled[method].mean())
 p=Y/f'models/{tag}_{method}.npz';tmp=p.with_suffix('.new')
 with tmp.open('wb')as fd:np.savez(fd,**compiled)
 tmp.replace(p)
 info=dict(scene=s,teacher=te,n=len(x),channels=raw.shape[1],tokens=tokenhash,coordinate_sha=sha(x0),
   lookup=sha(table),graph=sha(g.cpu().numpy()),valid=int((flags!=0).sum()),input=measure_s,
   prepare=loaded-start,compile=time.monotonic()-tic,elapsed=time.monotonic()-start,fd=max(errors),
   peak_MiB=t.cuda.max_memory_allocated()/2**20,sha={k:sha(a)for k,a in compiled.items()},
   file=hd(p),train=sha(q[train].cpu().numpy()),test=sha(q[val].cpu().numpy()),methods=result)
 save(Y/f'models/{tag}_{method}.json',info)
 print(tag,method,len(train),np.round(result[method]['weights'],4),round(info['elapsed'],2),flush=True)
if __name__=='__main__':
 t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False
 for method in ARMS:
  if sys.argv[1:] and method not in sys.argv[1:] and not any('_'in a for a in sys.argv[1:]):continue
  for s,te in TAGS:
   if any('_'in a for a in sys.argv[1:]) and s+'_'+te not in sys.argv[1:]:continue
   rec=Y/f'models/{s}_{te}_{method}.json'
   assert not rec.exists()
   fit_field(s,te,method)
