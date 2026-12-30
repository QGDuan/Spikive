from model7 import *
from table6 import read,write
from collections import defaultdict
import torch.nn.functional as F
V6=ROOT.parent/'gsn-joint'
plan=json.loads((ROOT/'plan.json').read_text())
def split(m):
 n,k=m.split('_',1);return n,'encoder' if 'enc' in k else 'native',k.endswith('32'),k.endswith('half')
def variants(name):
 files=[TMP/f'grids/{name}/{sc}/{i}.npz' for sc,d in plan.items()for i in d['train']+d['test']]
 assert len(files)==138 and all(p.is_file() for p in files),name
 with np.load(files[0])as a:
  keys=['full','half']
  if a['native'].shape[0]>32:keys.append('pc32')
  if 'encoder'in a and a['encoder'].shape[0]>32:keys+=['enc','enc32']
  if name.endswith('hi'):keys=['full','pc32']
 return [name+'_'+x for x in keys]
def grid(name,sc,v,key):
 with np.load(TMP/f'grids/{name}/{sc}/{v}.npz')as z:
  return torch.from_numpy(z[key].astype('f4')),z['rgb'][:2]
def basis(name,key):
 out=ROOT/'models';out.mkdir(exist_ok=True)
 p=out/f'{name}_{key}.npz'
 if p.exists():return torch.from_numpy(np.load(p)['W'])
 cov=None;files=[]
 for sc,d in plan.items():
  for v in d['train']:
   a,_=grid(name,sc,v,key);c,h,w=a.shape
   # Exactly 32x32 deterministic, equally spaced samples per training image.
   grid1=(torch.arange(32)+.5)/32
   z=a[:,(grid1*h).long()[:,None],(grid1*w).long()].flatten(1)
   z=F.normalize(z.double(),dim=0)
   if cov is None:cov=torch.zeros(c,c,dtype=torch.float64)
   cov+=z@z.T
   files.append([sc,v])
 vals,vec=torch.linalg.eigh(cov)
 u=vec[:,-32:].flip(1).T.contiguous()
 assert torch.allclose(u@u.T,torch.eye(32,dtype=u.dtype),atol=1.e-8)
 W=u.float();energy=float(vals[-32:].sum()/vals.sum())
 np.savez(p,W=W.numpy(),values=vals.numpy(),fraction=energy,images=np.array(files))
 print('basis',name,key,len(files),c,energy,flush=True)
 return W
def image(m,sc,v):
 name,key,reduce,half=split(m)
 z,size=grid(name,sc,v,key)
 c,h,w=z.shape
 if reduce:z=(basis(name,key)@z.flatten(1)).reshape(32,h,w)
 if half:z=F.interpolate(z[None],size=(max(1,h//2),max(1,w//2)),mode='area')[0]
 return z,size
def sample(z,size,xy):
 # Inverse pixel-center map of align_corners=False. Clamp only at outer edges.
 uv=(torch.as_tensor(xy,dtype=torch.float32)+.5)*2/torch.tensor([int(size[1]),int(size[0])])-1
 return F.grid_sample(z[None],uv[None,None],padding_mode='border',align_corners=False)[0,:,0].T
def retrieve(m):
 rows=[]
 for sc,d in plan.items():
  cases=[z for z in read(V6/f'eval/{sc}.csv') if z['method']=='observed'and z['click']=='0'and z['direction']=='A']
  gridset={v:image(m,sc,v)for v in d['test']}
  for q in cases:
   v=int(q['view']);src=int(q['src']);z,size=gridset[v];f,srcsz=gridset[src]
   with np.load(V6/'eval/masks'/f"{sc}_{q['idx']}_{v}.npz")as a:gt=a['gt'].astype(bool)
   assert tuple(gt.shape)==tuple(size) and gt.sum()>0
   prompt=sample(f,srcsz,[[int(q['x']),int(q['y'])]])[0]
   score=torch.einsum('c,chw->hw',F.normalize(prompt,dim=0),F.normalize(z,dim=0))
   sim=F.interpolate(score[None,None],size=tuple(size),mode='bilinear',align_corners=False)[0,0].numpy()
   assert np.isfinite(sim).all()
   rank=np.argsort(-sim.ravel(),kind='stable');sorted_x=sim.ravel()[rank];y=gt.ravel()[rank]
   ends=np.r_[np.flatnonzero(np.diff(sorted_x)),len(y)-1]
   tp=y.cumsum()[ends];ap=float(np.diff(np.r_[0,tp])@(tp/(ends+1))/tp[-1])
   rows.append(dict(scene=sc,method=m,idx=q['idx'],view=v,source=q['source'],size=q['size'],ap=ap,prior=gt.mean(),channels=z.shape[0],h=z.shape[1],w=z.shape[2],pos=sim[gt].mean(),neg=sim[~gt].mean()))
  del gridset
 assert len(rows)==113
 dest=ROOT/'retrieval';dest.mkdir(exist_ok=True)
 write(dest/f'{m}.csv',rows)
 print(m,*(round(np.mean([z['ap']for z in rows if z['size']!='dtu' and z['source']==k]),4)for k in ['True','False']),flush=True)
def report(name):
 a=[]
 for sc,t in plan.items():
  for v in t['train']+t['test']:
   with np.load(TMP/f'grids/{name}/{sc}/{v}.npz')as z:
    for key in ('native','encoder'):
     if key not in z:continue
     x=z[key]
     a.append(dict(model=name,scene=sc,view=v,train=int(v in t['train']),source=str(z['sha']),layer=key,C=x.shape[0],H=x.shape[1],W=x.shape[2],height=z['rgb'][0],width=z['rgb'][1],seconds=float(z['seconds']),peak=float(z['peak']),checksum=hashlib.sha256(x).hexdigest()))
 write(ROOT/f'metrics/grids_{name}.csv',a)
if __name__=='__main__':
 torch.set_num_threads(3)
 for name in sys.argv[1:]:
  arms=variants(name);report(name)
  for m in arms:
   if split(m)[2]:basis(name,split(m)[1])
  for m in arms:retrieve(m)
