"""Register a final optical surface to the frozen decoder. Only training views and raw SAM2 tokens.
No targets, reference predictions, masks, class labels, engineered groups or access to evaluation rays."""
from reobserve import *
from scipy.spatial import cKDTree
def screen(m,positions):
 w=[];u=[]
 for c in positions:
  a,b,e=optical(m,c);assert e<.001
  w.append(a);u.append(b*tensor(c['size']))
 return torch.stack(w,1),torch.stack(u,1)
def cuda(x):return torch.as_tensor(np.ascontiguousarray(x),device='cuda')
def regress(s):
 start=time.monotonic();tag='d_'+s
 d=A/'accurate'/s;o=D/s
 a=op.Scene(d/'sam2.ply');b=op.Scene(o/'sam2.ply');m=b.n
 previous=np.fromfile(d/'parent.i32','<i4')
 assert np.array_equal(previous[:m],np.arange(m))
 train=read(o/'camera.json');new=read(d/'input.json')
 ids=train['train']
 assert set(ids)<=set(new['train']) and not set(ids)&set(new['held']+new['unused'])
 cameras=[train['cameras'][str(i)]for i in ids]
 tab=np.load(Z/f'extended/raw/optics/map/{tag}_sam2.npz');assert list(tab['views'])==ids
 peak=cuda(tab['peak'].T);xy=cuda(tab['xy'].transpose(1,0,2)).float()+.5
 # The old GSN reads exactly the maximum-contribution pixel token on its 512-wide input.
 # Query that same camera and image with the new geometry. No mix of 512 and 1920 pixel coordinates.
 ms,us=screen(a,cameras);mt,ut=screen(b,cameras)
 valid=peak>0;mt=mt*valid
 S=tensor([c['size']for c in cameras]);ids0=(64*xy/S).long().clamp(0,63);ids1=(64*us/S).long().clamp(0,63)
 k0=ids0[:,:,0]+64*ids0[:,:,1];k1=ids1[:,:,0]+64*ids1[:,:,1]
 # A scalar similarity between two native token addresses. No token or network parameter is modified.
 table=torch.empty((len(ids),4096,4096),dtype=torch.float32,device='cuda')
 scales=[]
 for l,i in enumerate(ids):
  path=Z/f'extended/raw/tokens/sam2/{tag}_{i}.npy'
  t=np.load(path);h=read(path.with_suffix('.json'))
  assert sha(t)==h['data_sha256'] and h['rgb_sha256']==cameras[l]['rgb_sha'] and t.shape==(64,64,256)
  X=cuda(t).view(4096,256);Y=X.view(64,64,256)
  step=torch.cat([(Y[:,1:]-Y[:,:-1]).flatten(0,1),(Y[1:]-Y[:-1]).flatten(0,1)]).square().sum(1).median()
  assert step>0;scales.append(float(step))
  r=X.square().sum(1)
  d2=torch.addmm(r[:,None]+r[None],X,X.T,alpha=-2).clamp_min_(0);d2.fill_diagonal_(0.)
  table[l]=step/(step+d2)
 vs=ms.sum(1);vt=mt.sum(1)
 h0=(vt>0).cpu().numpy();rows=np.flatnonzero(h0)
 tree=cKDTree(b.base[rows,:3])
 dist,ix=tree.query(a.base[:,:3],k=16,workers=6);ix=rows[ix].astype('i4')
 near=cuda(ix);old=cuda(previous);sigma2=cuda((dist[:,0]**2+dist[:,1]**2).astype('f4')).clamp_min_(1.e-18)
 sc=torch.empty((a.n,3),device='cuda');R=torch.arange(len(ids),device='cuda')[None,None]
 out=torch.empty(a.n,dtype=torch.int32,device='cuda');only=torch.empty_like(out)
 for ar in torch.arange(a.n,device='cuda').split(24576):
  j=torch.cat([old[ar,None],near[ar]],1)
  x=us[ar,None];vi=ms[ar,None];vj=mt[j]
  # Bhattacharyya overlap of visible mass, plus screen distance scaled by the two projected footprints.
  joint=(vi*vj).sqrt()/(vs[ar,None,None]*vt[j][:,:,None]).sqrt().clamp_min_(1.e-18)
  dr=(x-ut[j]).square().sum(-1)
  same=joint/(1+dr/(1+(vi+vj)/np.pi))
  sq3=(a.xyz[ar,None]-b.xyz[j]).square().sum(-1)
  space=1/(1+sq3/sigma2[ar,None])
  common=table[R,k1[ar,None],k0[j]]
  geometry=same.sum(-1)*space
  evidence=(same*common).sum(-1)*space
  sc[ar,0]=evidence[:,0];sc[ar,1]=evidence.max(1).values;sc[ar,2]=geometry.max(1).values
  for score,dest in ((geometry,only),(evidence,out)):
   val,where=score.max(1)
   dest[ar]=torch.where(val>0,j.gather(1,where[:,None]).flatten(),old[ar])
 # True source IDs retain a representative while the new geometry is associated independently.
 out=from_tensor(out);only=from_tensor(only);sc=from_tensor(sc)
 record=dict(scene=s,old_xyz=sha(b.base[:,:3]),new_xyz=sha(a.base[:,:3]),n=a.n,old=m,source_visible=int(h0.sum()),train=ids,scales=scales,with_joint=int((sc[:,1]>0).sum()),old_score=float(sc[:,0].mean()),new_score=float(sc[:,1].mean()),variants={})
 for name,j in [('ray_only',only),('ray_native',out)]:
  j[:m]=previous[:m]
  record['variants'][name]=dict(sha=sha(j),changes=int((j!=previous).sum()),unassigned=int((np.bincount(j,minlength=m)==0).sum()))
  save(name,s,j,m)
 record['seconds']=time.monotonic()-start
 write(N/'metrics/address'/f'{s}.json',record)
 print(s,a.n,m,record['variants']['ray_native']['changes'],record['with_joint'],round(record['seconds'],2),flush=True)
if __name__=='__main__':
 torch.backends.cuda.matmul.allow_tf32=False
 for s in sys.argv[1:] or order:
  if not (N/'metrics/address'/f'{s}.json').exists():regress(s);torch.cuda.empty_cache()
