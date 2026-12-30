"""Estimate one synapse bank from multiscale perturbations within a single frozen field."""
from fit12 import *
def inputmap(kind,tag):
   folder=R/'learn'/kind
   c=np.fromfile(folder/(tag+'.idx'),'<u2')
   W=np.fromfile(folder/(tag+'.aff'),'u1').reshape(2048,2048)
   return gpu(c.astype('i8')),gpu(W).float()/255
def calc(sc,t,versions):
   st=time.monotonic()
   tag=sc+'_'+t;f,a=readcloud(sc,t)
   c,P=inputmap('contrast',tag)
   _,A=inputmap('assoc',tag)
   extra=any(v!='vote' for v in versions)
   if extra:
       _,L=inputmap('local',tag)
       m,H=inputmap('fine',tag)
   r,S=inputmap('spatial',tag)
   u,B=inputmap('native',tag)
   # Match two independent exposures through common 3D points, never across teachers.
   k=2048
   def cross(i,Y):
      U=torch.bincount(c*k+i,minlength=k*k).reshape(k,k).float()
      U=U/U.sum(1,keepdim=True).clamp_min(1)
      den=Y.diagonal().clamp_min(1.e-8)
      Y=(2.*Y/(den[:,None]+den[None,:])).clamp_max(1)
      return ((U.half()@Y.half())@U.T.half()).float().clamp(0,1)
   if extra:H=cross(m,H)
   S=cross(r,S);B=cross(u,B)
   n=torch.bincount(c,minlength=k).float()
   F=normalize(torch.zeros((k,32),device='cuda').index_add_(0,c,gpu(f)))
   C=F@F.T
   cn=C.mean(1)
   # Mixture of neighborhoods and competing null pairs. Calibrate cosine from the actual cloud.
   g=np.memmap(R/f'eval/{sc}.adj','u4',mode='r').reshape(-1,12)
   h=(np.arange(len(f))*2654435761%(2**32))
   i=np.arange(len(f))
   def sim(j):
      d=np.einsum('ij,ij->i',f,f[j]);return np.histogram(d,bins=256,range=(-1,1),density=False)[0]
   near=sim(g[i,h%12]);far=sim(h%len(f))
   th=(np.cumsum(far-near)[128:].argmax()+1)/128
   U=torch.sigmoid((C-th)*(4/max(.05,1-th)))
   # Cross-view/cross-scale recurrence, condition on both endpoints.
   for kind in versions:
      if kind=='vote':Y=(A+P+B+S)/4
      elif kind=='dual':Y=(A+P+B+H)/4
      elif kind=='finevote':Y=(P+L+B+H)/4
      elif kind=='adapt':
         broad=(A+B+S)/3;small=(H+P+L)/3
         # log-likelihood gain of a smaller nested region over the broader response
         V=((broad-small).clamp_min(0)*n[None])
         M=small*n[None]
         gap=(U*M).sum(1)/M.sum(1).clamp_min(1)-(U*V).sum(1)/V.sum(1).clamp_min(1)
         beta=gap.clamp(0,1)
         Y=(1-beta[:,None])*broad+beta[:,None]*small
      elif kind=='kernel':Y=(A+P+H+S+2*U)/6
      elif kind=='recur':Y=torch.sqrt(P*P.T)
      else:raise ValueError(kind)
      Y=Y.clamp(0,1);Y.fill_diagonal_(1);Y[0,:]=Y[:,0]=0
      out=R/'learn'/kind;out.mkdir(exist_ok=True,parents=True)
      W=np.rint(Y.cpu().numpy()*255).astype('u1')
      b=c.cpu().numpy().astype('<u2')
      b.tofile(out/f'{tag}.idx');W.tofile(out/f'{tag}.aff')
      (out/f'{tag}.json').write_text(json.dumps(dict(feature=sha(f),teacher=t,scene=sc,views=plan[sc]['train'],idx=sha(b),W=sha(W),density=(W>0).mean())))
   print(tag,round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.20)
    for t in ('sam1','sam2','dinov3','radio'):
        for sc in plan:calc(sc,t,sys.argv[1:])
