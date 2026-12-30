"""Independent frozen SAM2 encoder replay, train observations and paired render verification."""
from reobserve import *
from PIL import Image
from fast import fast
O=N.parent
ca=read(O/'gsn-v23/objects/cameras.json');q=read(U/'metrics/lineage.json')
all_d=read(Z/'extended/metrics/maps.json')
def im0(c):
 p=Path(c['source'])
 assert sha(p.read_bytes())==c['sha256']
 return np.array(Image.open(p).convert('RGB'))
def eval_core(s,cam):
 stats=[];d=N/'qa/rgb'/s
 files=[O/'gsn-v14/ply'/s,U/'core8'/s,U/'long8'/s]
 d.mkdir(parents=True,exist_ok=True)
 with torch.no_grad():
  for a,path in enumerate(files):
   m=op.Scene(path/'sam2.ply')
   for j,i in enumerate(q[s]['held']):
    c=cam[i];gt=im0(c);im=op.image(gt)
    y,alpha=fast(m,op.setting(c,3));row=op.metrics(y,im,alpha)
    if a==0:stats.append(dict(view=i))
    else:
     ref=next(h for h in read(path/'metrics.json')['held']if h['view']==i)
     for k0,k1 in [('base','original'),('refined',['','s768','s1860'][a])]:
      obj=stats[j]['original']if k0=='base'else row
      assert abs(ref[k0]['psnr']-obj['psnr'])<.001 and abs(ref[k0]['ssim']-obj['ssim'])<.0001,(s,i,ref[k0],obj)
    stats[j][['original','s768','s1860'][a]]=row
    if a==2:
     panel=np.array(Image.open(path/f'{i}.png'));stats[j]['pixel_error']=float(np.abs(panel[:,-gt.shape[1]:].astype(float)-op.pic(y)).mean())
     assert stats[j]['pixel_error']<.005
   del m
 write(d/'verify.json',stats)
def extended_rgb(c,p):
 img=np.array(Image.open(Path(p['base'])/c['name']).convert('RGB'))
 return cv2.resize(img,tuple(c['size']),interpolation=cv2.INTER_AREA)
def run(tag,e):
 path=N/'qa/feature'/f'{tag}.json'
 if path.exists():return
 ext=tag.startswith('d_');s=tag[2:]if ext else tag
 if ext:
  p=read(D/s/'camera.json');cams={int(k):v for k,v in p['cameras'].items()}
  ids=p['train'];basis=np.load(D/s/'basis.npz');assert list(basis['views'])==ids
  mu=tensor(basis['mu']);folder=D/s
  root=Z/'extended/raw'
 else:
  cams={c['view']:c for c in ca[s]}
  if not (N/'qa/rgb'/s/'verify.json').exists():eval_core(s,cams)
  ids=read(O/'gsn-features/plan.json')[s]['train']; assert set(ids)<=set(q[s]['train'])
  basis=np.load(O/f'gsn-v9/models/general9/local/{s}_sam2.npz');mu=tensor(basis['mean']);folder=O/'gsn-v14/ply'/s
  root=O/'gsn-v26/raw'
 W=tensor(basis['W']);dc=W@mu
 tab=np.load(root/f'optics/map/{tag}_sam2.npz');assert list(tab['views'])==ids
 xy=tab['xy'];peak=tab['peak']
 current=folder if not ext else (U/'long'/s)
 m=op.Scene(current/'sam2.ply')
 if ext:
  old=ply(folder);assert np.array_equal(old[:,61:93],m.base[:,61:93]) and np.array_equal(old[:,:3],m.base[:,:3])
 f=F.normalize(tensor(m.base[:,61:93]),dim=1)
 rows=[];sumf=torch.zeros_like(f);strength=torch.zeros(len(f),device='cuda')
 for a,i in enumerate(ids):
  c=cams[i];rgb=extended_rgb(c,p) if ext else im0(c)
  z=root/f'tokens/sam2/{tag}_{i}.npy';rec=read(z.with_suffix('.json'));ref=np.load(z,allow_pickle=False)
  assert sha(ref)==rec['data_sha256'] and sha(rgb)==rec['rgb_sha256'if ext else 'source_rgb_sha256'],(tag,i,'rgb')
  raw,fields=e.extract(rgb);v=from_tensor(raw)
  cosine=float(F.cosine_similarity(tensor(ref),raw,dim=2).mean())
  assert cosine>.9999
  t1,t2=[torch.einsum('dc,chw->dhw',wk,vv) for wk,vv in zip((W[:,:32],W[:,32:]),fields)]
  w,h=c['size']
  def interp(u,size):return F.interpolate(u[None],size=size,mode='bilinear',align_corners=False)[0]
  grid=F.normalize((interp(t1,(h,w))+interp(t2,(h,w))if ext else t1+interp(t2,t1.shape[-2:]))-dc[:,None,None],dim=0)
  weight,uv,err=optical(m,c)
  j=torch.where(weight>0)[0];u=uv[j]
  g=F.normalize(F.grid_sample(grid[None],(u*2-1)[None,None],padding_mode='border',align_corners=False)[0,:,0].T,dim=1)
  sumf[j]+=weight[j,None]*g;strength[j]+=weight[j]
  jp=torch.as_tensor(np.flatnonzero(peak[a]>0),device='cuda')
  pu=(tensor(xy[a])[jp]+.5)/tensor(c['size'])
  pc=(pu*64).long().clamp(0,63);cur=(uv[jp]*64).long().clamp(0,63)
  valid=(weight[jp]>0)
  pexact=(pc==cur).all(1)
  rows.append(dict(view=i,rgb=sha(rgb),raw_original=sha(ref),raw_recomputed=sha(v),raw_cosine=cosine,max_diff=float(abs(ref-v).max()),bit_exact=sha(v)==sha(ref),on_old=int(len(jp)),on_current=int(len(j)),common=int(valid.sum()),common_exact=int((pexact&valid).sum()),alpha_err=float(err)))
 f2=F.normalize(sumf,dim=1);active=strength>0
 score=(f*f2).sum(1);wrong=(f.roll(123,0)*f2).sum(1)
 res=dict(tag=tag,field=read(current/'sam2.json')['ply_sha'],n=len(f),views=rows,observed=int(active.sum()),nonzero=int((f.norm(dim=1)>0).sum()),similarity=float(score[active].mean()),wrong_address=float(wrong[active].mean()),weighted=float((score*strength).sum()/strength.sum()),old_rows_reproduced=sum(r['bit_exact'] for r in rows))
 print(tag,len(ids),res['old_rows_reproduced'],res['similarity'],res['wrong_address'],res['weighted'],flush=True)
 write(path,res)
if __name__=='__main__':
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;cv2.setNumThreads(1)
 e=Frozen()
 for tag in sys.argv[1:]or [*q,*all_d]:run(tag,e);torch.cuda.empty_cache()
