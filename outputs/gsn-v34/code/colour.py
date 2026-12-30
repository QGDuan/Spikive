"""Train-only optical adjustment for linear DC. No trainable appearance code or postprocessing.
At fixed visibility w_ip, sum_i w_ip <= 1. Jensen bounds the cross term in squared loss
by sum_i w_ip * ||d_i||². The following parallel update minimizes that bound.
The nonnegative per-ray SH clamp may change active sets. This is a candidate, not a guaranteed held-view improvement."""
from base34 import *
import argparse
C0=0.28209479177387814
def refine(s,source,target,feed=frames):
 dst=directory(s,target);dst.mkdir(exist_ok=True,parents=True)
 if (dst/'done.json').exists():return
 before=time.monotonic()
 base=baseline(s);src=directory(s,source) if source!='old' else base
 prev=read(src/'sam2.json')
 m=op.Scene(src/'sam2.ply')
 m.rest.requires_grad_(False);m.radius.requires_grad_(False);m.op.requires_grad_(False);m.quat.requires_grad_(False)
 numer=torch.zeros_like(m.dc);denom=torch.zeros_like(numer);logs=[]
 for i,x,c in feed(s):
  y,a=fast(m,op.setting(c,3))
  residual=op.image(x)-y.detach()
  top=torch.autograd.grad(y,m.dc,residual,retain_graph=True)[0]/C0
  weights=torch.autograd.grad(y,m.dc,torch.ones_like(y))[0]/C0
  numer+=top;denom+=weights
  logs.append([i,float(residual.square().mean().detach()),float(a.mean().detach()),sha(x)])
  del y,a,residual,top,weights
 gain=denom.clamp_min(0)
 # A single pixel of zero residual per parameter regularizes glancing and under-observed surfels.
 delta=numer/(gain+1.)
 assert torch.isfinite(delta).all()
 with torch.no_grad():
  m.dc.add_(delta/C0)
 r=m.export(dst/'sam2.ply')
 z=ply(dst)
 assert np.array_equal(z[:,:6],m.base[:,:6])and np.array_equal(z[:,9:],m.base[:,9:])
 r.update(geometry_sha=sha(z[:,:61]))
 write(dst/'sam2.json',r)
 if source!='old':parent=np.fromfile(src/'parent.i32','<i4')
 else:parent=np.arange(m.n,dtype='<i4')
 parent.tofile(dst/'parent.i32')
 info=dict(n=m.n,parent=sha(parent),cloud=r['ply_sha'])
 write(dst/'done.json',dict(ref=read(base/'sam2.json')['ply_sha'],n=m.n,field=info,train=[a[0] for a in logs],raw=logs,dc_rms=float(delta.square().mean().sqrt()),prior=prev['ply_sha'],seconds=time.monotonic()-before))
 print('linear adjustment',s,float(delta.abs().mean()),round(time.monotonic()-before,2),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('scenes',nargs='+');a.add_argument('--source',default='surface')
 z=a.parse_args();settings()
 for s in z.scenes:
  refine(s,z.source,z.source+'_dc');torch.cuda.empty_cache()
