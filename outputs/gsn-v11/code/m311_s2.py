"""Replay SAM2.1 Hiera-L on 120 training views, keeping original upsampling with no post-encoder PCA.
Run after source code/u11.sh, with V10-identical rays in P11_TMP/rays.
"""
from u11lift import *
from a11_pixels import PROJECT, workspace, load_image, digest
from core.gsn_features.sam_family import SAM2
from pathlib import Path
import argparse

@torch.inference_mode()
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--out',type=Path,default=Path('/dev/shm/gsn11/s2up'))
 a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(2)
 torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory)
 ref={(r['scene'],int(r['view']),r['layer']):r for r in read(MET/'r10_extract_sam2.csv')}
 rays={r['scene']:r for r in read(MET/'g10_rays.csv')}
 rows=[];frames=[]
 engine=SAM2('cuda')
 assert not engine.model.training and not any(p.requires_grad for p in engine.model.parameters())
 h=digest(Path(engine.checkpoint));print('frozen checkpoint',h,flush=True)
 for sc in ['scan97','horse','garden','room','truck','lounge','bonsai','scan24']:
  start=time.monotonic()
  with np.load(tmp/f'rays/{sc}.npz')as z:
   xy,peak,views=z['xy'],z['peak'],z['views'].tolist()
  assert sha(xy)==rays[sc]['xy_sha']and sha(peak)==rays[sc]['peak_sha']
  p=b.plan[sc];assert views==p['train']and len(views)==15 and not set(views)&set(p['test'])
  with np.load(b.j.HERE/f'models/surface_{sc}.npz')as z:surface=z['surface'].T
  d=workspace(sc)
  sizes=[];fields=[]
  for v in views:
   rgb=load_image(d/'images_undistorted'/p['files'][str(v)])
   inputs=engine.extract(rgb)
   row=dict(scene=sc,view=v,rgb=sha(rgb),checkpoint=h)
   for k in ['native','encoder']:
    r=ref[sc,v,k]
    assert row['rgb']==r['source']
    arr=inputs[k].cpu().numpy().astype('<f2')
    assert arr.shape==tuple(int(r[h])for h in ['C','H','W'])
    row[k]=sha(arr)
    assert row[k]==r['checksum']==r['v7'],(sc,v,k,row[k],r['checksum'])
    if k=='native':fields.append(torch.from_numpy(arr).float())
   frames.append(row)
   sizes.append(rgb.shape[:2])
  f=pull(fields,sizes,peak,surface,xy)
  assert f.dtype==np.float32 and f.shape==(len(peak[0]),32)
  path=a.out/(sc+'.bin')
  if not path.exists():
   tmpfile=path.with_suffix('.part')
   with tmpfile.open('xb')as w:f.tofile(w)
   tmpfile.rename(path)
  assert digest(path)==sha(f)
  m=json.loads((root/f'ply/{sc}/sam2.json').read_text())
  old=np.memmap(root/'ply'/m['path'],'<f4',mode='r',offset=m['header'],shape=(m['n'],110))[:,61:93]
  archive=H.parent/f'gsn-v9/models/general9/local/{sc}_sam2'
  stamp=json.loads(archive.with_suffix('.json').read_text())
  with np.load(archive.with_suffix('.npz'))as z:
   assert z['W'].shape==(32,288) and sha(z['W'])==stamp['projection']
  assert sha(old)==m['feature_sha']==stamp['feature'] and len(stamp['frames'])==15
  assert np.array_equal(np.any(old!=0,axis=1),np.any(f!=0,axis=1))
  row=dict(scene=sc,n=len(f),valid=int((np.linalg.norm(f,axis=1)>0).sum()),field=sha(f),joint32=sha(old),basis_sha=stamp['projection'],
           rays_xy=sha(xy),rays_peak=sha(peak),surface=sha(surface),seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
  rows.append(row)
  write(root/'metrics/m311_s2.csv',rows);write(root/'metrics/m311_s2_frames.csv',frames)
  print(sc,row['field'],row['valid'],round(row['seconds'],1),row['peak_mib'],flush=True)
  del fields,f,old,xy,peak,surface,inputs
 assert len(frames)==120
if __name__=='__main__':main()
