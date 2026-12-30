"""Self-supervised response in 3D with 12-NN and frozen features only.
The two propagation lengths are fixed in advance. No pseudo-instance or image file is read.
"""
from paths import *
import time,torch
from torch.nn.functional import normalize
def gpu(a):return torch.from_numpy(np.ascontiguousarray(a)).cuda()
def transition(g,F,scale):
 # Symmetric number of physical contacts. A second transition discounts feature discontinuity.
 i,j=gpu(g['i']),gpu(g['j'])
 v=gpu(g['v']);dist=(1.-(F[i]*F[j]).sum(1)).clamp_min_(0)
 A=F.new_zeros((len(F),len(F)))
 A[i,j]=v*torch.exp((-scale*dist/max(.01,1.-float(g['T']))).clamp(-23,0))
 A.div_(A.sum(1,keepdim=True).clamp_min_(1.e-8)); A.diagonal().add_(1.);A.mul_(.5)
 return A
def estimate(g):
 F=gpu(g['F'])
 a=transition(g,F,0.)
 f=F
 for _ in range(8):f=a@f
 spread=(1-(f*F).sum(1)).clamp_min_(1e-3)
 width=max(.01,1.-float(g['T']))
 spread.clamp_(.01*width,5.*width)
 del a
 h=transition(g,F,4.).half()
 for _ in range(3):h=h@h
 z=h@h;mid=z@h
 for _ in range(3):z=z@z
 diff=(1-F@F.T).clamp_min_(0).div_(spread[:,None])
 def kernel(x):
  response=x.T.float()
  response.div_(response.amax(1,keepdim=True).clamp_min_(1e-8)).clamp_min_(1e-9)
  response.log_().add_(4).add_(diff,alpha=-2).sigmoid_()
  response.fill_diagonal_(1);response[0]=0;response[:,0]=0
  return response
 return kernel(mid),kernel(z)
def compress(h,g,n=2048):
 # Address encoding from this field's own 3D impulse responses (adapted from self12_fit).
 F=gpu(g['F']);l=len(F)
 rng=np.random.default_rng(3112)
 mass=gpu(g['mass']).clip(min=.001); mass[0]=0
 R0=gpu(rng.standard_normal((l,128),dtype='f4'))
 embed=normalize((h.half()@(R0*mass.sqrt()[:,None]).half()).float())
 X=normalize(torch.cat([embed,.5*F],1))
 C=X[gpu(rng.choice(np.arange(1,l),n-1,replace=False))]
 for _ in range(8):
  j=(X.half()@C.half().T).argmax(1)
  A=torch.zeros((n-1,l),device='cuda',dtype=torch.half)
  A[j,torch.arange(l,device='cuda')]=mass.half(); A[:,0]=0
  C=normalize((A@X.half()).float())
 key=j.cpu().numpy().astype('u2')+1;key[0]=0
 codes=key[g['code']]
 U=F.new_zeros((n,l));U[gpu(key.astype('i8')),torch.arange(l,device='cuda')]=mass
 U=U/U.sum(1,keepdim=True).clamp_min_(1e-6)
 return codes,U.half()
def project(h,U):
 W=((U@h.half())@U.T).float()
 W.fill_diagonal_(1.);W[:,0]=0;W[0]=0
 assert W.isfinite().all()
 return (W.clamp(0,1)*255).round().byte().cpu().numpy()
@torch.no_grad()
def train(s,t):
 start=time.monotonic();tag=s+'_'+t
 with np.load(R/'work'/f'{tag}.npz',allow_pickle=False) as z:g=dict(z)
 gate=read(M/'time12'/f'{tag}.json')
 for k in ['xyz','adj','feature']:assert str(g[k])==gate[k+'_sha']
 mid,wide=estimate(g)
 code,U=compress(mid,g)
 A,B=project(mid,U),project(wide,U)
 np.savez_compressed(M/'links'/f'{tag}.npz',codes=code,F24=A,Wide24=B)
 info=dict(scene=s,teacher=t,n=len(code),codes=sha(code),F24=sha(A),Wide24=sha(B),
           cells=int(len(np.unique(code[code>0]))),density=float((A>0).mean()),wide_density=float((B>0).mean()),
           xyz=str(g['xyz']),feature=str(g['feature']),adj=str(g['adj']),sec=time.monotonic()-start)
 print(tag,info['cells'],info['density'],info['wide_density'],round(info['sec'],2),flush=True)
 write(M/'links'/f'{tag}.json',info)
 return info
if __name__=='__main__':
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 write(R/'metrics/fields.json',[train(s,t)for s,t in TAGS])
