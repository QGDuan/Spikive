"""Historical V31 validation only, never read new V32 cameras or labels."""
from pathlib import Path
import sys,os,time
T32=Path(__file__).resolve().parents[1];V31=T32.parent/'spikive-v31';where=V31/'judge'
tag=sys.argv[1]
sys.path.insert(0,str(where));os.chdir(where)
from judge31_ext import *
import pandas as pd
M=T32/tag/'old'
@torch.inference_mode()
def run(s):
 f=M/f'{s}.npz';dest=f.with_suffix('.csv')
 if dest.exists():return
 t0=time.monotonic()
 while not f.is_file():
  if time.monotonic()-t0>180:raise RuntimeError(s)
  time.sleep(.6)
 with np.load(f)as h:bat=dict(h)
 net,cols,psha=optical(s,'current')
 batch=[a for a in rows(where/f'eval/current/{s}.csv') if a['arm']=='V31' and int(a['source'])==0]
 readings=[]
 for view in sorted(set(int(a['view'])for a in batch)):
  c=common.C[s,view];n=np.prod(c['size'])
  group=[a for a in batch if int(a['view'])==view]
  q={int(a['i'])for a in group}
  pred=projection(net,cols,c,{(key,i):v[i]for key,v in bat.items()for i in q})
  with np.load(where/f'references/{s}_{view}.npz')as r:
   for a in group:
    i=int(a['i']);ref=r[a['x']+'_'+a['y']][int(a['k'])]
    assert sha(ref)==a['ref']and psha==a['ply_sha']
    for k in bat:
     stat=measure(pred[k,i],ref,pred['coverage'],n)
     readings.append(dict(scene=s,i=i,name=a['name'],size=a['size'],view=view,arm=k,fp_frame=stat['fp']/n,**stat))
 pd.DataFrame(readings).to_csv(dest,index=False)
 del net,cols
 gc.collect();torch.cuda.empty_cache();print(s,len(readings),flush=True)
def report():
 d=pd.concat(pd.read_csv(p)for p in sorted(M.glob('*.csv')))
 g=d.groupby(['scene','i','name','size','arm'])[['iou','precision','recall','fp_frame']].mean().reset_index()
 g.to_csv(M.parent/'points.csv',index=False)
 a=[]
 for label in ['all','large','small','medium']:
    f=g if label=='all'else g[g['size']==label]
    h=f.groupby(['arm','scene'])[['iou','precision','recall','fp_frame']].mean().groupby('arm').mean()
    h['label']=label;a.append(h)
 r=pd.concat(a);r.to_csv(M.parent/'summary.csv')
 print(r.round(4))
 print(g[g.name.isin(['铜马像','红盖小罐','木门'])].pivot(index='arm',columns='name',values='iou').round(4))
if __name__=='__main__':
 for s in sys.argv[2:]or list(common.seeds):run(s)
 report()

