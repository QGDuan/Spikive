"""Read-only held-view feature and RGB rendering after the training-view projection is closed."""
from check28 import *
def emit(s):
 src=A/'accurate'/s if s in order else U/'long'/s
 dst=N/'current'/('d_'+s);dst.mkdir(exist_ok=True,parents=True)
 previous=read(src/'sam2.json');w=read(N/'metrics'/f'{s}.json')
 assert w['ply']==previous['ply_sha']
 x=ply(src);a=np.load(B/'observations'/s/'field.npz')
 fresh=a['feature'];vis=a['count']
 assert fresh.shape==(len(x),32) and sha(fresh)==w['feature'] and np.isfinite(fresh).all()
 assert np.array_equal(fresh[vis==0],x[vis==0,61:93])
 with (src/'sam2.ply').open('rb')as fp:header=fp.read(previous['header'])
 z=x.copy();z[:,61:93]=fresh;assert (z[:,93:]==0).all()
 temp=dst/'field.part'
 with temp.open('wb')as f:f.write(header);z.tofile(f)
 inf=dict(previous,ply_sha=sha(temp.read_bytes()),geometry_sha=sha(z[:,:61]),feature_sha=sha(fresh),xyz_sha=sha(z[:,:3]),
        parent_source=previous['ply_sha'],original_feature=sha(x[:,61:93]),original_xyz=sha(x[:,:3]),observed=int((vis>0).sum()),unobserved=int((vis==0).sum()),
        role='Frozen FHGS 32D cross-view field. Decoder weights and native encoder lookup are separate assets.')
 assert inf['xyz_sha']==inf['original_xyz'] and inf['geometry_sha']==sha(x[:,:61])
 temp.replace(dst/'sam2.ply');write(dst/'sam2.json',inf)
 np.savez(dst/'observation.npz',count=vis,weight=a['weight'],code=a['code'],mass=a['mass'])
 spec=A/'accurate'/s/'input.json' if s in order else N/'metrics/cameras'/f'{s}.json'
 write(dst/'input.json',read(spec))
 (dst/'basis.npz').write_bytes((D/s/'basis.npz').read_bytes())
 return dst
def feature(m,f,c):
 render=raster.GaussianRasterizer(raster_settings=rs(c));opac=m.op.sigmoid();sc=m.radius.exp();qt=F.normalize(m.quat,dim=1)
 y=[]
 for cf in F.pad(f,(0,1)).split(3,1):
  a,_,aux=render(means3D=m.xyz,means2D=m.dummy,colors_precomp=cf.contiguous(),opacities=opac,scales=sc,rotations=qt)
  y.append(a)
 return F.normalize(torch.cat(y)[:32],dim=0),aux[1]
def score_field(m,c,f,target):
 h,alpha=feature(m,f,c)
 num=(h*target).sum(0)
 return num,alpha
def held(tag,e):
 ext=tag.startswith('d_');s=tag[2:] if ext else tag
 out=N/'qa/held'/f'{tag}.json'
 if out.exists():return
 if ext:
  prepared=emit(s);cfg=op.CONFIG[tag];ids=cfg['held'];basis=np.load(prepared/'basis.npz');mu=tensor(basis['mu'])
  info=read(prepared/'input.json')
  assert set(ids).isdisjoint(info['train'])
  if s in order:
   _,spec=op.prepare(s,False);raw=[op.sensor(s,spec[v],1920)for v in ids]
   test=read(A/'metrics/calibrated'/s/'tested.json')
   assert all(test[str(i)]==r for i,(_,r)in zip(ids,raw))
   check=read(A/'metrics/calibrated'/s/'views.json')
   metric=lambda i,k:next(r for r in check if r['stage']==['v31','accurate'][k] and r['view']==i)
   base=U/'long'/s;cur=A/'accurate'/s
  else:
   p,cams=op.read_plan(s);frm=op.calibrated(s,cams,p,ids);raw=[frm[v][1:]for v in ids]
   check=read(U/f'metrics/native/{tag}.json')
   metric=lambda i,k:next(r for r in check if r['ticks']==[2000,8000][k] and r['view']==i)
   base=D/s;cur=U/'long'/s
  old=op.Scene(base/'sam2.ply');now=op.Scene(prepared/'sam2.ply')
  x=ply(cur)
  assert np.array_equal(x[:,:61],now.base[:,:61])
 else:
  ids=q[s]['held'];cams={r['view']:r for r in ca[s]}
  raw=[(im0(cams[i]),cams[i])for i in ids]
  base=O/'gsn-v14/ply'/s;cur=U/'long8'/s
  old=op.Scene(base/'sam2.ply');now=op.Scene(cur/'sam2.ply')
  check=read(N/'qa/rgb'/s/'verify.json')
  metric=lambda i,k:next(r for r in check if r['view']==i)[['original','s1860'][k]]
  basis=np.load(O/f'gsn-v9/models/general9/local/{s}_sam2.npz');mu=tensor(basis['mean'])
  dst=N/'current'/s
  dst.mkdir(exist_ok=True,parents=True)
  for fn in ['sam2.ply','sam2.json']:
   if not (dst/fn).exists():(dst/fn).symlink_to(base/fn)
 W=tensor(basis['W']);dc=W@mu
 records=[]
 with torch.no_grad():
  for idx,(rgb,c) in zip(ids,raw):
   _,fields=e.extract(rgb)
   w,h=c['size']
   def interp(u,sz):return F.interpolate(u[None],size=sz,mode='bilinear',align_corners=False)[0]
   b1,b2=[torch.einsum('dc,chw->dhw',wk,v)for wk,v in zip([W[:,:32],W[:,32:]],fields)]
   if ext:T=F.normalize(interp(b1,(h,w))+interp(b2,(h,w))-dc[:,None,None],dim=0)
   else:T=F.normalize(interp(F.normalize(b1+interp(b2,b1.shape[-2:])-dc[:,None,None],dim=0),(h,w)),dim=0)
   gt=op.image(rgb);r=dict(view=int(idx),image=sha(rgb),size=[w,h]); scores={}
   cfg=op.setting(c,3)
   for k,(name,m) in enumerate([('base',old),('next',now)]):
    y,a=fast(m,cfg);rgb_score=op.metrics(y,gt,a);check0=metric(idx,k)
    assert abs(rgb_score['psnr']-check0['psnr'])<.002 and abs(rgb_score['ssim']-check0['ssim'])<.0002,(tag,idx,k,rgb_score,check0)
    r[name]=rgb_score
    scores[name]=score_field(m,c,tensor(m.base[:,61:93]),T)
   if ext:
    scores['inherited']=score_field(now,c,tensor(x[:,61:93]),T)
    assert torch.equal(scores['next'][1],scores['inherited'][1])
   # Evaluate both on all visible mass of this surface, and on the common footprint of both reconstructions.
   common=torch.minimum(scores['base'][1],scores['next'][1])
   for name,(dot,alpha) in scores.items():
    if name not in r:r[name]={}
    r[name]['cos']=float((dot*alpha).sum()/alpha.sum())
    r[name]['common']=float((dot*common).sum()/common.sum())
   records.append(r)
   del T,gt,scores,common,dot,alpha
 print(tag,len(ids),[(k,round(np.mean([r[k]['cos'] for r in records]),4))for k in (['base','inherited','next'] if ext else ['base','next'])],flush=True)
 write(out,dict(tag=tag,source=read(base/'sam2.json')['ply_sha'],candidate=read((prepared if ext else cur)/'sam2.json')['ply_sha'],views=records))
if __name__=='__main__':
 cv2.setNumThreads(1);net=Frozen()
 for tag in sys.argv[1:]or [*ca,*all_d]:
  if not tag.startswith('d_') or (N/'metrics'/f'{tag[2:]}.json').exists():held(tag,net);torch.cuda.empty_cache()
