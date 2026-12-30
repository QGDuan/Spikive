"""Historical development panels only. New, frozen clicks are scored separately."""
from emit import *
from collections import defaultdict
import torch,time
H=O/'gsn-v34'
sys.path[:0]=[str(O/'gsn-v32/judge')]
import score
sys.path[:0]=[str(H/'code')]
import paired_eval as prev
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(3400*2**20/torch.cuda.get_device_properties(0).total_memory)
label=sys.argv[1];Z=V/'work'/label
r1=csvread(Q/'judge/views.csv');r2=csvread(Q/'paired/metrics/matched_transfers.csv')
cam=js(O/'gsn-v29/extended/judge/cameras.json');ref=O/'gsn-v33/judge/references/selected.npz'
@torch.inference_mode()
def process(s,bank):
 t=time.monotonic();meta=js(Z/(s+'.json'));seeds=meta['seeds']
 arms=list(meta['methods'])
 with np.load(Z/(s+'.npz'))as a:pred=dict(a)
 n=meta['methods'][arms[0]]['n']
 for k in arms:assert sha(pred[k])==meta['methods'][k]['sha']
 folder=Q/f'current/{s}'
 net=score.from_ply(folder/'sam2.ply',3)
 pipe=score.SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
 bg=torch.zeros(3,device='cuda');cols=torch.zeros((n,3),device='cuda')
 rows=[]
 def one(panel,i,r,mask,truth,k):
  q,v=int(r['q']),int(r['view'])
  tp=int((mask&truth).sum());fp=int(mask.sum())-tp;fn=int(truth.sum())-tp
  iou=tp/max(1,tp+fp+fn)
  if k=='W14':
   y=float(r['iou' if panel=='extended'else 'v35_iou'])
   assert abs(y-iou)<1e-8,(s,panel,q,v,y,iou)
  a=meta['methods'][k]['results'][i]
  rows.append(dict(scene=s,panel=panel,q=q,size=r['size'],name=r['name'],view=v,method=k,seed=seeds[i],iou=iou,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),tp=tp,fp=fp,fn=fn,lit=a['selected'],ms=a['ms']))
 groups=defaultdict(list)
 for r in r1:
  if r['scene']==s and r['arm']=='direct' and r['panel']=='extended'and int(r['source'])==0:groups[int(r['view'])].append(r)
 for v,rr in groups.items():
  c=next(x for x in cam[s]if int(x['view'])==v);w,h=c['size']
  y=score.project(c,net,pipe,bg,cols,{(k,int(r['q'])):pred[k][int(r['q'])]for k in arms for r in rr})
  for r in rr:
   i=int(r['q']);assert int(r['hit'])==seeds[i]
   f=bank[r['ref']];assert sha(f)==r['ref'];truth=score.bits(f,w*h)
   for k in arms:one('extended',i,r,score.bits(y[k,i],w*h),truth,k)
 del net,cols
 selected=[r for r in r2 if s=='d_'+r['extension']]
 if selected:
  c0=js(H/f'paired/cameras/{s[2:]}.json')
  start=len(js(Q/'judge/nomask/seeds.json')[s])
  index={q['q']:start+i for i,q in enumerate(js(Q/f'paired/inputs/{s[2:]}.json')['queries'])}
  m=prev.op.Scene(folder/'sam2.ply')
  for v in sorted(set(r['view']for r in selected)):
   rr=[r for r in selected if r['view']==v];d=c0[v];keep,warp=prev.grid(d);w,h=d['old']['size']
   render=prev.raster.GaussianRasterizer(raster_settings=prev.rs(d['new']))
   for r in rr:
    i=index[int(r['q'])];f=bank[r['ref_sha']];assert sha(f)==r['ref_sha'];truth=score.bits(f,w*h).reshape(h,w)&keep
    for j in range(0,len(arms),3):
     col=np.zeros((n,3),dtype='f4');batch=arms[j:j+3]
     for l,k in enumerate(batch):col[:,l]=np.unpackbits(pred[k][i],count=n)
     y,_,aux=render(means3D=m.xyz,means2D=m.dummy,colors_precomp=prev.tensor(col),opacities=m.op.sigmoid(),scales=m.radius.exp(),rotations=prev.F.normalize(m.quat,dim=1))
     out=prev.from_tensor(warp(y)>=.5)
     for l,k in enumerate(batch):one('paired',i,r,out[l]&keep,truth,k)
     del y,aux
 table(Z/f'{s}.csv',rows)
 print(s,len(rows),'%.1fs'%(time.monotonic()-t),flush=True)
if __name__=='__main__':
 with np.load(ref)as bank:
  for s in sys.argv[2:] or list(js(Q/'judge/nomask/seeds.json')):
   for repeat in range(300):
    if (Z/(s+'.npz')).exists():break
    time.sleep(1)
   process(s,bank);torch.cuda.empty_cache()

