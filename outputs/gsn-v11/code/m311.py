"""Build a fresh SAM3 field on the V10 pure RGB geometry. Never edits archived or site assets."""
import os,sys,argparse,hashlib,tempfile,json,shutil,gc,subprocess
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from m311_backend import Vision,authorized_path,shape_check,PROJECT,filehash,REVISION
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'gsn-v10'
SC=['scan97','horse','garden','room','truck','lounge','bonsai','scan24']
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def unit(x):return F.normalize(x,dim=0)
def resize(x,hw):return F.interpolate(x[None],size=hw,mode='bilinear',align_corners=False)[0]
def fit(frames,mode):
 """Independent, train-only mean and quarter-power variance rescaling, no copied bases."""
 if mode=='native':return None
 g=(torch.arange(32)+.5)/32
 def sample(x):
  h,w=x.shape[1:]
  return unit(x[:,(g*h).long()[:,None],(g*w).long()].flatten(1))
 keys=('native','encoder')if mode=='joint' else ('encoder',)
 z=torch.cat([torch.cat([sample(r[k])for k in keys],0)for r in frames],1).double()
 mu=z.mean(1);z=z-mu[:,None]
 val,P=torch.linalg.eigh(z@z.T/z.shape[1]);val=val.flip(0)
 floor=val[32:].clamp_min(0).mean()
 W=P.flip(1)[:,:32].T/(val[:32,None]+floor).clamp_min(1.e-12).pow(.25)
 if not torch.isfinite(W).all() or val[31]<=0:raise ValueError('Degenerate SAM3 projection')
 return dict(mean=mu.float(),W=W.contiguous().float(),spectrum=val)
def readout(r,basis):
 if basis is None:return r['native']
 W,mu=basis['W'],basis['mean']
 def project(x,sl):
  return (W[:,sl]@(unit(x).flatten(1)-mu[sl,None])).reshape(32,*x.shape[1:])
 if W.shape[1]==256:return unit(project(r['encoder'],slice(None)))
 y=project(r['native'],slice(32));z=project(r['encoder'],slice(32,None))
 return unit(y+resize(z,y.shape[1:]))
def inputs(sc,rays):
 import g10_physics as p
 import u11lift as u
 record=next(x for x in u.read(u.MET/'g10_rays.csv')if x['scene']==sc)
 views=u.b.plan[sc]['train']
 if len(views)!=15 or set(views)&set(u.b.plan[sc]['test']):raise ValueError('Expected train-only views')
 path=rays/(sc+'.npz')if rays else None
 if path and path.is_file():
  with np.load(path,allow_pickle=False)as z:
   xy=z['xy'];peak=z['peak']
   if z['views'].tolist()!=views:raise ValueError('Mismatched ray camera ids')
 else:
  with tempfile.TemporaryDirectory()as td:xy,peak=p.collect(sc,p.ob.build(Path(td)))
 if sha(xy)!=record['xy_sha']or sha(peak)!=record['peak_sha']:raise ValueError('Ray lineage mismatch')
 with np.load(u.b.j.HERE/f'models/surface_{sc}.npz',allow_pickle=False)as z:surface=z['surface'].T
 return views,xy,peak,surface

def new_field(sc,engine,folder,mode,rays):
 import u11lift as u
 from input5_geometry import workspace
 from r10_pack import restore
 sys.path[:0]=[str(PROJECT),str(PROJECT/'libs')]
 from utils.image import load_image
 views,xy,peak,surface=inputs(sc,rays)
 d=workspace(sc);meta=u.b.plan[sc]
 expected={int(r['view']):r['source']for r in u.read(u.MET/'r10_extract_sam2.csv')if r['scene']==sc}
 frames=[];sizes=[];history=[]
 for v in views:
  rgb=load_image(d/'images_undistorted'/meta['files'][str(v)])
  if sha(rgb)!=expected[v]:raise ValueError('RGB digest mismatch')
  dense=engine.extract(rgb)
  grids={k:x.detach().cpu().half().float().contiguous()for k,x in dense.items()}
  if any(not x.isfinite().all()for x in grids.values()):raise ValueError('Nonfinite grid')
  history.append(dict(view=v,rgb=sha(rgb),**{k:sha(x.numpy())for k,x in grids.items()}))
  frames.append(grids);sizes.append(rgb.shape[:2]);del dense
 basis=fit(frames,mode)
 vectors=u.pull([readout(r,basis)for r in frames],sizes,peak,surface,xy)
 del frames
 if vectors.shape!=(len(peak[0]),32)or not np.any(vectors):raise ValueError('No SAM3 points')
 checked=dict(xy=sha(xy),peak=sha(peak),surface=sha(surface));del xy,peak,surface
 head,a=restore(sc,'safe_rgb')
 if a.shape!=(len(vectors),110)or a.dtype!=np.dtype('<f4'):raise ValueError('Invalid V10 RGB geometry')
 geo=sha(a[:,:61]);a[:,61:93]=vectors;a[:,93:]=0
 dest=folder/'sam3.ply'
 if shutil.disk_usage(folder).free<a.nbytes+len(head)+1024**2:raise OSError('Insufficient output space')
 h=hashlib.sha256(head);h.update(np.ascontiguousarray(a))
 with dest.open('xb')as fp:fp.write(head);a.tofile(fp)
 if filehash(dest)!=h.hexdigest():raise IOError('PLY write verification failed')
 q=dict(scene=sc,teacher='sam3',checkpoint_sha=engine.checkpoint_sha,revision=REVISION,
        mode=mode,projection=None,n=len(a),header=len(head),bytes=dest.stat().st_size,path=sc+'/sam3.ply',frames=history,
        ply_sha=h.hexdigest(),feature_sha=sha(vectors),geometry_sha=geo,valid=int(np.any(vectors,1).sum()),
        geometry='V10 safe_rgb, frozen. SAM3 is not geometry retraining.',aux='17 zeros. SH calculated on click.',rays=checked)
 if basis:
  pp=folder/'projection.npz';np.savez(pp,**{k:x.numpy()for k,x in basis.items()})
  q['projection']=dict(shape=list(basis['W'].shape),sha=filehash(pp))
 (folder/'sam3.json').write_text(json.dumps(q,indent=2)+'\n')
 print(sc,q['valid'],q['feature_sha'],flush=True)

def train_head(folder,sc):
 import r4_sem as align
 from unittest.mock import patch
 if not (align.D/f'banks/{sc}.npz').is_file():
  raise FileNotFoundError(f'Rebuild the official V4 training-ray bank for {sc} with r4_head.py and set R4. No other model is substituted.')
 q=json.loads((folder/'sam3.json').read_text());src=folder/'sam3.ply'
 if q['scene']!=sc or q['teacher']!='sam3' or q['ply_sha']!=filehash(src)or not q['checkpoint_sha']:raise ValueError('Unverified SAM3 PLY')
 a=np.memmap(src,'<f4','r',offset=q['header'],shape=(q['n'],110))
 x=a[:,61:93].copy()
 if sha(x)!=q['feature_sha']or sha(a[:,:61])!=q['geometry_sha']:raise ValueError('Field no longer matches manifest')
 dest=folder/'semantic'
 if dest.exists():raise FileExistsError(dest)
 index={};rows=[]
 with tempfile.TemporaryDirectory(dir=folder)as td:
  path=Path(td)/'readout'
  def field(s,t):
   if (s,t)!=(sc,'sam3'):raise ValueError('Unexpected source')
   return q,x
  with patch.object(align,'out',path),patch.object(align,'field',field):
   align.run(sc,'sam3',index,rows)
  readout=index[sc+'-sam3']
  assert readout['dimension']==1536 and readout['hidden']==128 and readout['bytes']==264836
  assert readout['align']=='radio_v4_h_3d_siglip2_g' and readout['featureSha']==sha(x)
  (path/'index.json').write_text(json.dumps(index,indent=2)+'\n')
  (path/'spatial_check.json').write_text(json.dumps(rows,indent=2,default=float)+'\n')
  path.rename(dest)
 print('Learned 3D alignment. No native image-prompts or image-mask heads used.',flush=True)

def click(folder,sc,seed,ids):
 from p11prep import adj
 with tempfile.TemporaryDirectory()as td:
  graph=Path(td)/'adj.i32';adj(sc).tofile(graph)
  cmd=['node',str(ROOT/'code/m311_click.cjs'),str(folder),sc,str(seed),str(graph)]
  if ids:cmd.append(str(ids))
  subprocess.run(cmd,check=True)

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('action',choices=['check','build','head','click'])
 parser.add_argument('--scene',nargs='+',choices=SC,default=['scan97'])
 parser.add_argument('--out',type=Path)
 parser.add_argument('--checkpoint',type=Path);parser.add_argument('--sha256')
 parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 parser.add_argument('--rays',type=Path,help='Optional verified V10 train rays directory. Otherwise recompute on CPU.')
 parser.add_argument('--mode',choices=['native','joint','encoder'],default='native')
 parser.add_argument('--id',type=int);parser.add_argument('--ids',type=Path)
 args=parser.parse_args()
 if args.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
 torch.set_num_threads(2)
 if args.action=='check':
  result=shape_check()
  try:result['checkpoint_available']=authorized_path(args.checkpoint).exists()
  except FileNotFoundError:result['checkpoint_available']=False
  return print(json.dumps(result,indent=2))
 if args.out is None:parser.error('Specify a separate directory with --out')
 if args.action=='click'and (args.id is None or len(args.scene)!=1):parser.error('click needs --id and one --scene')
 if args.action=='build':
  try:ck=authorized_path(args.checkpoint)
  except FileNotFoundError as e:parser.error(str(e))
  if args.device=='cuda':
   n=torch.cuda.get_device_properties(0).total_memory
   torch.cuda.set_per_process_memory_fraction(min(1.,6*2**30/n))
  engine=Vision().load_frozen(ck,args.device,args.sha256)
  args.out.mkdir(parents=True,exist_ok=True)
 for sc in args.scene:
  path=args.out/sc
  if args.action=='build':
   if path.exists():raise FileExistsError(path)
   with tempfile.TemporaryDirectory(dir=args.out)as td:
    tmp=Path(td)/'result';tmp.mkdir()
    new_field(sc,engine,tmp,args.mode,args.rays)
    tmp.rename(path)
   gc.collect()
  elif args.action=='head':train_head(path,sc)
  else:click(path,sc,args.id,args.ids)
if __name__=='__main__':main()
