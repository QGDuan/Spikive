"""Rebuild cold sparse inputs from training exposures only, no pre-trained PLY."""
import sys,os,json,hashlib,time,gc,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from train_extended import RUN,config,make_trainer
from input5_geometry import workspace
from parallax5 import colmap_views,collect,fit_reference,residual
from initial_views import donors,write_ply
from support5 import conditional
from perf5 import save
import torch
ROOT=Path(__file__).resolve().parents[1]
CACHE=Path('/dev/shm/gsn6/inputs')
DEST=ROOT/'input'
def prepare(sc):
 src=workspace(sc)
 views=colmap_views(src)
 val=views[2::6];train=[v for v in views if v not in val]
 base=collect(train)
 pids,ix=np.unique(base.track,return_inverse=True)
 paired=fit_reference(base,pids)
 keep=np.isfinite(paired['equal']).all(1)&np.isfinite(paired['robust']).all(1)
 uv=base.uv
 for key in ('equal','robust'):
  err=residual(base,paired[key][ix])
  np.logical_and.at(keep,ix,np.isfinite(err))
 sizes=np.array([Image.open(src/'images_undistorted'/x.name).size for x in train])
 sel=np.where(keep[ix]&(uv>=0).all(1)&(uv<sizes[base.frame]).all(1))[0]
 order=sel[np.argsort(base.frame[sel],kind='stable')]
 names=np.array([Path(v.name).stem for v in train]);held=[Path(v.name).stem for v in val]
 d=dict(names=names,ptr=np.r_[0,np.bincount(base.frame[order],minlength=len(names)).cumsum()],exposure=names,
  track=base.track[order],pids=pids[keep],uv=uv[order],xyz=paired['equal'][keep],error=err[order])
 r=donors(src,d,workers=2)
 assert not set(held)&set(r['view'].ravel())
 out=CACHE/sc;out.mkdir(exist_ok=True,parents=True)
 for k in ('images','images_undistorted','semantics','images.bin','cameras.bin'):
  if not (out/k).exists():(out/k).symlink_to(src/k)
 for a in ['raw','input']:
  target=out/(a+'.ply')
  if a=='input':r['xyz']=paired['robust'][np.searchsorted(pids,r['ids'])]
  if not target.exists():write_ply(target,r,a=='input')
 report=dict(scene=sc,registered=len(views),held=held,train=names.tolist(),tracks=len(r['ids']),distinct=len(np.unique(base.shot)),
   changed=int(np.any(r['features'][:,0]!=r['features'][:,1],axis=1).sum()),raw_count=sum(len(v.ids)for v in train),unique_count=len(base.track))
 for a in ('equal','robust'):
  e=residual(base,paired[a][ix])[order];report[a]=np.percentile(e,[50,90]).tolist()
 (DEST/(sc+'.json')).write_text(json.dumps(report,indent=1))
 print(report,flush=True)
def train(sc,arm,steps=5500):
 t0=time.time()
 paired=arm=='steady'
 output=DEST if not paired else ROOT/'steady'/'paired'
 output.mkdir(exist_ok=True,parents=True)
 donor='input' if arm=='steady' else arm
 file=output/f'{sc}_{arm}.csv'
 if file.is_file() and (not paired or (output/f'{sc}_reset.csv').exists()):return
 c=config(RUN/f'scenes/{sc}/config.json');c['project']=RUN/'corrected';c['input_path']=workspace(sc)/'images'
 sys.path[:0]=[str(c['project']),str(c['project']/'libs')]
 from core.renderer import render
 from utils import ssim
 rec=json.loads((DEST/f'{sc}.json').read_text())
 src=CACHE/sc
 with tempfile.TemporaryDirectory(dir=CACHE)as td:
  root=Path(td);c['workspace']=root
  for k in ('images','images_undistorted','semantics','images.bin','cameras.bin'):(root/k).symlink_to(src/k)
  (root/'points3d_with_features.ply').symlink_to(src/f'{donor}.ply')
  tr=make_trainer(c,root,steps,prepared=True);tr._setup_optimizer()
  cams={str(v.image_name):v for v in tr.cameras.ready_cameras('train')}
  assert set(rec['train'])|set(rec['held'])==set(cams)
  rng=np.random.default_rng(24);seq=sum([list(rng.permutation(rec['train'])) for _ in range(steps//len(rec['train'])+1)],[])[:steps]
  assert not set(seq)&set(rec['held'])
  key=hashlib.sha256(','.join(seq).encode()).hexdigest()
  g=tr.gaussians;assert g.num_points==rec['tracks']
  reset_steps=[]
  if arm=='steady':
   # Do not change opacity_reset_interval, which independently controls pruning.
   def record_only():reset_steps.append(it)
   g.reset_opacity=record_only
  before=g.get_semantic.detach().cpu().numpy().copy()
  from plyfile import PlyData
  ref=PlyData.read(src/f'{donor}.ply')['vertex'].data
  assert np.array_equal(before,np.stack([ref[f'semantic_{j}']for j in range(32)],1))
  def verify():
   after=g.get_semantic.detach().cpu().contiguous().numpy()
   def bits(a):return a.view(np.dtype((np.void,a.shape[1]*4))).ravel()
   assert not g.get_semantic.requires_grad and g.get_semantic.grad is None and np.isin(bits(after),bits(np.ascontiguousarray(before))).all()
  rows=[];cutoff=tr.densification.densify_grad_threshold
  fork=2999
  both=list(enumerate(seq,1))
  if paired:both+=both[fork:]
  for tick,(it,v) in enumerate(both,1):
   if tick==steps+1:
    assert reset_steps==[3000]
    verify()
    g.save_ply(str(CACHE/f'{sc}_preserved.ply'));save(file,rows)
    arm='reset';file=output/f'{sc}_{arm}.csv'
    rows=[dict(r,arm=arm) for r in rows if r['step']<=fork]
    checkpoint=root/'split.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==snapshot
    # Restore our own complete torch object graph atomically. This preserves
    # optimizer references, moments, trainable & frozen tensors and accumulators.
    params,rng_cpu,rng_gpu=torch.load(checkpoint,weights_only=False)
    g.__dict__.update(params)
    del params
    del g.reset_opacity
    assert g.optimizer.param_groups[0]['params'][0] is g._xyz
    assert g.num_points==rows[-1]['n'] and g.active_sh_degree==2
    verify()
    torch.set_rng_state(rng_cpu);torch.cuda.set_rng_state(rng_gpu)
    del rng_cpu,rng_gpu
    print(sc,'restored branch',it,snapshot,flush=True)
   cam=cams[v];g.update_learning_rate(it)
   if it%1000==0:g.oneupSHdegree()
   pkg=render(cam,g,tr.pipe,tr.background);loss=tr.loss_computer(pkg,cam,it)
   F,C=conditional(pkg['rend_alpha'],pkg['rend_fgt_dist'],pkg['rend_fcf_dist'])
   tot=loss['total']-loss['feature_gt']-loss['feature_cf']+.025*(F+C)
   if it==1:assert torch.allclose(tot.detach(),loss['total'].detach(),atol=1.e-6)
   tot.backward()
   with torch.no_grad():
    tr.densification.densify_grad_threshold=cutoff if g.num_points<480000 else 1.e12
    tr.densification.step(it,g,pkg,tr.cameras_extent)
    if it<steps:g.optimizer.step();g.optimizer.zero_grad(set_to_none=True)
    if it%250==0:
     print(sc,arm,it,g.num_points,round(time.time()-t0,1),float(tot.detach()),flush=True)
    if it in (1000,2000,2999,3100,3500,steps):
     verify()
     for j,n in enumerate(rec['held']):
      camera=cams[n];q=render(camera,g,tr.pipe,tr.background);img=q['render'].clamp(0,1);gt=camera.gt_image_cuda().clamp(0,1)
      A=q['rend_alpha'];h=img.shape[1]//2
      def ps(a):return float(-10*torch.log10(a.square().mean()))
      def edges(x):
       d=(x[:,:-1,1:]-x[:,:-1,:-1]).square()+(x[:,1:,:-1]-x[:,:-1,:-1]).square()
       return d.mean(0).sqrt()
      delta=img-gt
      rows.append(dict(scene=sc,arm=arm,step=it,view=n,train_order=key,init=len(before),n=g.num_points,psnr=ps(delta),ssim=float(ssim(img,gt)),edge_mae=float((edges(img)-edges(gt)).abs().mean()),top_psnr=ps(delta[:,:h]),bottom_psnr=ps(delta[:,h:]),upper=float((A[:,:h]>=.5).float().mean()),lower=float((A[:,h:]>=.5).float().mean()),coverage=float((A>=.5).float().mean()),cost=float(q['rend_fgt_dist'].sum()/A.sum())))
      if it==steps:
       for name,im in [(arm,img),('ref',gt)]:
        if name=='ref' and arm!='raw':continue
        Image.fromarray((im.permute(1,2,0)*255).round().byte().cpu().numpy()).save(output/f'{sc}_{name}_{n}.jpg',quality=95)
      del q;camera.release_gpu_cache()
   del tot,loss,F,C,pkg
   if paired and it==fork:
    checkpoint=root/'split.pt'
    assert all(a.grad is None for a in g.parameters())
    torch.save(({k:v for k,v in vars(g).items() if not callable(v)},torch.get_rng_state(),torch.cuda.get_rng_state()),checkpoint)
    snapshot=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    print(sc,'saved branch',it,snapshot,flush=True)
  verify()
  if arm=='steady':assert reset_steps==[3000],reset_steps
  g.save_ply(str(CACHE/f'{sc}_{arm}.ply'))
  save(file,rows);tr.cleanup()
if __name__=='__main__':
 CACHE.mkdir(parents=True,exist_ok=True);DEST.mkdir(exist_ok=True)
 if sys.argv[1]=='prepare':
  for sc in sys.argv[2:]:prepare(sc)
 else:train(*sys.argv[1:])
