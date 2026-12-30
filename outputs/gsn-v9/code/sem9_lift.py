"""Surface lifting and local frozen-feature classification. No target annotations."""
from sem9_labels import *
import export8 as E,base8 as b,torch,hashlib,numpy as np,gzip,gc,time,sys
from torch.nn import functional as F
from table6 import write as table
from grid7 import plan
RAYS=Path(os.getenv('SEM9_RAYS','/dev/shm/gsn9/general/rays'))
NCLS=len(ZH)+1
DETAIL=os.getenv('SEM9_DETAIL','1')=='1'
def tensor(x):return torch.as_tensor(x,device='cuda')
def dist(sc,v):
 with np.load(HOME/f'posteriors/{sc}/{v}.npz')as z, np.load(HOME/f'parts/{sc}/{v}.npz')as t:
  label=tensor(z['label']).long().flatten(1)
  score=tensor(z['score']).float().flatten(1)
  h,w=z['shape'];ph,pw=z['label'].shape[1:]
  # Restore the conditional ADE posterior. The text readout already used in the
  # first pass is replaced by an aligned multiscale part distribution.
  score[label>150]=0
  score=score/score.sum(0,keepdim=True).clamp_min(1.e-8)
  cls=tensor(t['c1']).long().reshape(1,-1)
  prob=tensor(t['p1']).float().reshape(1,-1)
  assert score.sum(0).min()>.99
  if DETAIL:
   # A local noun and its parent can both be true. Do not force a narrow
   # part prompt to compete with the whole object at every crop.
   with np.load(HOME/f'detail/{sc}/{v}.npz')as d:
    keys=tensor(d['classes']).long()
    val=tensor(d['score']).float().flatten(1)
   part=torch.isin(keys,tensor([9,155,156,157,158,159]))
   obj,ix=val[~part].max(0,keepdim=True)
   cls=torch.where(obj>prob,keys[~part][ix],cls)
   prob=torch.maximum(prob,obj)
   sub,k=val[part].max(0,keepdim=True)
   # Soft evidence for a part. When context is more likely than the
   # part, discount the part by its own odds against context.
   odds=sub/(1.-sub).clamp_min(1.e-8)
   sub=sub*odds.clamp_max(1.)
   # Conditional mixture P(child) + [1-P(child)] P(whole).
   cats=torch.cat([label,cls,keys[part][k]])
   ev=torch.cat([score*(1-prob)*(1-sub),prob*(1-sub),sub])
   assert (ev.sum(0)-1.).abs().max()<.0001
   return cats,ev,h,w,ph,pw
  return torch.cat([label,cls]),torch.cat([score*(1-prob),prob]),h,w,ph,pw
def lift(sc,z):
 with np.load(RAYS/f'{sc}.npz')as data:
  assert data['views'].tolist()==plan[sc]['train'] and set(plan[sc]['train']).isdisjoint(plan[sc]['test'])
  xy=data['xy'];peak=data['peak']
 n=len(z.surface)
 posterior=torch.zeros((n,NCLS),device='cuda')
 effective=torch.zeros((n,1),device='cuda')
 support=tensor(z.surface).float()
 for i,v in enumerate(plan[sc]['train']):
  index=np.flatnonzero(peak[i]>0)
  chosen=tensor(index)
  cats,scores,h,w,ph,pw=dist(sc,v)
  px,py=tensor(xy[i,index].astype('i8')).T
  pix=((2*py+1)*ph//(2*h))*pw+(2*px+1)*pw//(2*w)
  power=(support[chosen,i]+.5*tensor(peak[i,index]))/255.
  k=cats[:,pix]
  s=scores[:,pix]*power[None,:]
  for j in range(len(s)):
   posterior[chosen,k[j]]+=s[j]
  effective[chosen,0]+=1
 mass=posterior.sum(1,keepdim=True)
 p=posterior/mass.clamp_min(1.e-9)
 assert (mass>0).sum()==(effective>0).sum()
 return p,mass,effective
def semantic(z,sc,name,p,m,e):
 h,a=E.restore(sc,name)
 f=tensor(a[:,61:93].copy())
 assert f.shape==(len(p),32)and b.j.digest(np.ascontiguousarray(a[:,61:93]))==json.loads((b.MODELS/f'{name}_refine_cascade/surface_{sc}.json').read_text())['semantics']
 ii=z.f.row.astype(np.int64);nb=(z.f.edges>>12).astype(np.int64)
 source=tensor(np.repeat(np.arange(len(p)),np.diff(ii)))
 target=tensor(nb)
 # A single level of support on the original graph. Masked evidence cannot
 # turn into a synthetic label behind an occluder. Bandwidth from local data.
 weight=torch.zeros(len(nb),device='cuda')
 for pos in range(0,len(nb),180000):
  r=slice(pos,pos+180000)
  weight[r]=(1.-(f[source[r]]*f[target[r]]).sum(1)).clamp_min(0)
 scale=weight.mean().clamp_min(torch.finfo(f.dtype).eps)
 weight=(-weight/scale).exp()*m[target,0]/e[target,0].clamp_min(1)
 # The graph vote has the strength of one average surface observation.
 pool=torch.zeros_like(p)
 for pos in range(0,len(nb),70000):
  r=slice(pos,pos+70000)
  pool.index_add_(0,source[r],p[target[r]]*weight[r,None])
 degree=tensor(np.diff(ii)).clamp_min(1)[:,None]
 out=p*m+pool/degree
 labels=out.argmax(1).byte()
 labels[m[:,0]==0]=0
 x=labels.cpu().numpy()
 assert len(x)==len(a) and x.max()<NCLS
 binary=gzip.compress(x.tobytes(),compresslevel=8,mtime=0)
 assert gzip.decompress(binary)==x.tobytes()
 file=OUT/f'{sc}-{name}.bin'
 tmp=file.with_suffix('.tmp');tmp.write_bytes(binary);tmp.replace(file)
 return dict(scene=sc,teacher=name,n=len(a),valid=int((x>0).sum()),classes=int(len(np.unique(x[x>0]))),frozen=b.j.digest(np.ascontiguousarray(a[:,61:93])),sha256=hashlib.sha256(x.tobytes()).hexdigest(),bytes=len(binary),bandwidth=float(scale),changed=int(((p.argmax(1)!=labels)&(m[:,0]>0)).sum()))
@torch.inference_mode()
def main():
 write();rows=[]
 torch.cuda.set_per_process_memory_fraction(4000*2**20/torch.cuda.get_device_properties(0).total_memory)
 for sc in sys.argv[1:]or ('scan97','scan24','garden','truck','horse','room','lounge','bonsai'):
  z=b.j.Decoder(sc,threads=1,training=True)
  p,m,e=lift(sc,z)
  np.save(HOME/f'{sc}_raw.npy',p.argmax(1).byte().cpu().numpy())
  for name in E.ARMS[1:]:
   row=semantic(z,sc,name,p,m,e);rows.append(row)
   print(sc,name,row['bytes'],row['changed'],row['classes'],flush=True)
  del z,p,m,e
  gc.collect();torch.cuda.empty_cache()
  if len(sys.argv)==1:table(ROOT/'metrics/semantic9_nodes.csv',rows)
 print('total',sum(x['bytes']for x in rows),'peak',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
