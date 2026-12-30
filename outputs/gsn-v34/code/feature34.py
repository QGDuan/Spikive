"""Compare the actual inherited FHGS payload against an independent held-out frozen image encoding."""
from base34 import *
from verify_field import score_field
@torch.inference_mode()
def measure(e,s):
 path=H/f'qa/features/{s}.json'
 if path.is_file():return
 src=directory(s,'surface');dst=baseline(s)
 prev=read(N/'qa/held'/('d_'+s+'.json'));byid={v['view']:v for v in prev['views']}
 parent=np.fromfile(src/'parent.i32','<i4')
 m=op.Scene(src/'sam2.ply');old=ply(dst)
 assert len(parent)==m.n and parent.max()<len(old) and np.bincount(parent,minlength=len(old)).min()>=1
 for k in range(0,m.n,64000):
  r=slice(k,k+64000)
  assert np.array_equal(m.base[r,61:].view('u4'),old[parent[r],61:].view('u4'))
 basis=np.load(dst/'basis.npz')
 W=tensor(basis['W']);dc=W@tensor(basis['mu'])
 f=tensor(m.base[:,61:93]);rows=[]
 for v,x,c in frames(s,False):
  ref=byid[v]
  assert ref['image']==sha(x)
  _,grids=e.extract(x)
  w,h=c['size']
  def interp(u):return F.interpolate(u[None],size=(h,w),mode='bilinear',align_corners=False)[0]
  a,b=[torch.einsum('dc,chw->dhw',p,z) for p,z in zip([W[:,:32],W[:,32:]],grids)]
  truth=F.normalize(interp(a)+interp(b)-dc[:,None,None],dim=0)
  dot,mass=score_field(m,c,f,truth)
  rows.append(dict(view=v,image=sha(x),ref=ref['next']['cos'],new=float((dot*mass).sum()/mass.sum())))
  del dot,mass,truth
 print('feature',s,round(np.mean([r['ref'] for r in rows]),5),round(np.mean([r['new']for r in rows]),5),flush=True)
 write(path,dict(scene=s,checkpoint=e.check,rows=rows,feature=sha(m.base[:,61:93]),parent=sha(parent),checked=m.n))
if __name__=='__main__':
 settings();todo=sources.copy();e=Frozen()
 while todo:
  for s in todo.copy():
   if not (directory(s,'surface')/'done.json').is_file():continue
   measure(e,s);torch.cuda.empty_cache();todo.remove(s)
  if todo:time.sleep(6)
