"""Re-render the exact 600 archived SAM2 prompts from the deployed browser output.
The V14 ground-truth evaluation files are not the paired same-angle SAM2 references."""
from paired_eval import *
import pandas as pd
O=H.parent;Q=H/'gold';V=O/'gsn-v14/fresh/metrics';GT=O/'gsn-joint/eval/masks'
@torch.inference_mode()
def evaluate(ply_root=None,observe=None):
 a=pd.read_csv(V/'fresh14_V14_views.csv');a=a[a.teacher=='sam2']
 hist=read(V/'fresh14_web_V14.json')
 items=[];result=[];web=read(Q/'proof.json'); assert sha((V/'fresh14_web_V14.json').read_bytes())==web['archive']
 archive={v['scene']:v for v in hist['replays']if v['teacher']=='sam2'}
 for s,b in a.groupby('scene'):
  root=(H/'current' if ply_root is None else ply_root)/s;info=read(root/'sam2.json')
  positions=b[b.source==1];r=read(Q/(s+'.json'))
  assert info['ply_sha']==archive[s]['ply']==sha((root/'sam2.ply').read_bytes())and info['feature_sha']==archive[s]['feature']
  assert r['same']and r['sha']==archive[s]['result']==sha((Q/(s+'.ids')).read_bytes())
  assert len(positions)==len(r['items'])
  raw=np.fromfile(Q/(s+'.ids'),'<u4');off=0;byid={}
  for pt,row in zip(positions.itertuples(),r['items']):
   assert (row['view'],row['x'],row['y'],row['seed'],row['n'],row['sha'])==(pt.src,pt.x,pt.y,pt.picked,pt.n,pt.id_sha)
   assert all(row[k]for k in ['pickMatch','orderMatch','eventMatch','countMatch','wavesMatch'])
   ids=raw[off:off+row['n']];off+=len(ids);assert sha(ids)==row['sha'] and ids[0]==pt.picked
   byid[pt.idx,pt.draw]=ids
   items.append(dict(scene=s,target=pt.target,idx=pt.idx,draw=pt.draw,src=pt.src,x=pt.x,y=pt.y,seed=pt.picked,n=pt.n,sha=pt.id_sha,ms=row['ms'],elapsed=row['elapsed'],**row['events']))
  assert off==len(raw)
  m=op.Scene(root/'sam2.ply');cols=torch.zeros((m.n,3),device='cuda')
  for v,d in b.groupby('view'):
   c=pair.old[s][v];w,h=c['size'];buf=d.to_dict('records');renderer=raster.GaussianRasterizer(raster_settings=rs(c))
   for start in range(0,len(buf),3):
    sub=buf[start:start+3];cols.zero_()
    for j,entry in enumerate(sub):
     ix=byid[entry['idx'],entry['draw']];cols[torch.as_tensor(ix.astype('int64'),device='cuda'),j]=1.
    y,_,aux=renderer(means3D=m.xyz,means2D=m.dummy,colors_precomp=cols,opacities=m.op.sigmoid(),scales=m.radius.exp(),rotations=F.normalize(m.quat,dim=1))
    data=from_tensor(y>=.5)
    for j,e in enumerate(sub):
     ref=GT/f"{s}_{e['idx']}_{v}.npz"
     with np.load(ref) as gt:truth=gt['gt'].astype(bool)
     val=data[j];assert truth.shape==val.shape==(h,w)
     actual=sha(np.packbits(val));tp=int((truth&val).sum());fp=int(val.sum())-tp;fn=int(truth.sum())-tp
     if observe is not None: observe(s,e,val,truth)
     iou=tp/max(1,tp+fp+fn)
     result.append(dict(scene=s,idx=e['idx'],target=e['target'],draw=e['draw'],src=e['src'],view=v,source=e['source'],id_sha=e['id_sha'],mask=actual,archived=e['mask_sha'],equal=actual==e['mask_sha'],fp=fp,fn=fn,area_equal=fp==e['fp']and fn==e['fn'],iou=iou,ref_iou=e['iou'],delta=iou-e['iou']))
  print(s,len(positions),len(b),sum(int(t['equal'])for t in result if t['scene']==s),flush=True)
  del m,cols;torch.cuda.empty_cache()
 scores(Q/'clicks.csv',items);scores(Q/'views.csv',result)
 p=pd.DataFrame(items);q=pd.DataFrame(result);row=dict(release=web['release'],targets=int(p[['scene','idx']].drop_duplicates().shape[0]),clicks=len(p),match_seed=len(p),match_ids=len(p),match_events=len(p),images=len(q),source=int(q.source.sum()),transfers=int((1-q.source).sum()),pixel_equal=int(q.equal.sum()),area_equal=int(q.area_equal.sum()),max_delta=float(q.delta.abs().max()),source_iou=float(q[q.source==1].iou.mean()),transfer_iou=float(q[q.source==0].iou.mean()),worker_p50=float(p.ms.median()),worker_p95=float(p.ms.quantile(.95)),elapsed_p50=float(p.elapsed.median()),elapsed_p95=float(p.elapsed.quantile(.95)))
 print(row);write(Q/'summary.json',row)
 assert len(p)==600 and len(q)==1130 and row['targets']==60 and q.equal.all()and q.area_equal.all()
if __name__=='__main__':
 settings();torch.cuda.set_per_process_memory_fraction(.15)
 while not (Q/'proof.json').exists():time.sleep(2)
 evaluate()
