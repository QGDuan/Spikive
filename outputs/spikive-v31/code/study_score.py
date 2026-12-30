"""Post-lock, independent 2x2 mechanism study on the same IDs, no new blind claim."""
from pathlib import Path
import sys,os,time
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'judge'));os.chdir(root/'judge')
from judge31_ext import *
import pandas as pd
M=root/'study';modes=['SpectrumCompress','SpectrumCharge','ContrastCompress','ContrastCharge']
@torch.inference_mode()
def panel(id,mod,sub,phase):
 home=D/sub;z=M/f'{id}/views.csv'
 if z.is_file():return
 rows_all=[]
 for s in mod.seeds:
  with np.load(M/f'{id}/{s}.npz')as h:bat={k:h[k] for k in modes}
  with np.load(root/f'free/{id}/{s}.npz')as h:assert np.array_equal(bat[modes[0]],h['V31'])
  net,cols,plysha=optical(s,phase)
  refs=[a for a in rows(home/f'eval/{phase}/{s}.csv')if a['arm']==('V31'if phase=='current'else'V31Old') and int(a['source'])==0]
  assert refs
  for view in sorted(set(int(a['view'])for a in refs)):
   c=mod.C[s,view];n=np.prod(c['size'])
   group=[a for a in refs if int(a['view'])==view]
   q={int(a['i'])for a in group}
   pred=projection(net,cols,c,{(mode,i):v[i]for mode,v in bat.items()for i in q})
   with np.load(home/f'references/{s}_{view}.npz')as r:
    for a in group:
     i=int(a['i']);ref=r[a['x']+'_'+a['y']][int(a['k'])]
     assert sha(ref)==a['ref'] and sha(pred[modes[0],i])==a['mask'] and plysha==a['ply_sha']
     for key in modes:
      stat=measure(pred[key,i],ref,pred['coverage'],n)
      rows_all.append(dict(scene=s,i=i,name=a['name'],group=a['group'],size=a['size'],view=view,arm=key,**stat))
  del net,cols
  gc.collect();torch.cuda.empty_cache()
  print(id,s,len(rows_all),flush=True)
 pd.DataFrame(rows_all).to_csv(z,index=False)
def summarize():
 summary=[]
 for label in ['new','new-extra','new-reserve','predictions']:
  d=pd.read_csv(M/f'{label}/views.csv')
  for sub in ['all','N','small','medium','large','d_room','d_Horse','d_Barn','d_Train','d_dtu_15','d_dtu_23','d_bicycle','d_scan24']:
   q=d if sub=='all'else d[d['size'].eq(sub)|d['group'].eq(sub)|d['scene'].eq(sub)]
   if q.empty:continue
   m=q.groupby(['arm','scene','i'])[['iou','precision','recall']].mean().groupby(['arm','scene']).mean()
   for k,g in m.groupby(level=0):
    e=q[q.arm==k];diff=g.loc[k].iou-m.loc[modes[0]].iou
    ci=np.percentile(np.random.default_rng(3109).choice(diff.values,size=(10000,len(diff))).mean(1),[2.5,97.5])
    summary.append(dict(panel=label,subset=sub,arm=k,scenes=len(g),points=e.groupby(['scene','i']).ngroups,views=len(e),**g.mean().to_dict(),delta=diff.mean(),lo=ci[0],hi=ci[1]))
 a=pd.DataFrame(summary);a.to_csv(M/'summary.csv',index=False)
 print(a[(a.panel=='new')&a.subset.isin(['all','small','large'])].round(4).to_string(index=False))
if __name__=='__main__':
 for name,mod,sub,phase in [('new',common,'','current'),('new-extra',extra_common,'extra','current'),('new-reserve',reserve_common,'reserve','current'),('predictions',common,'','legacy')]:
  panel(name,mod,sub,phase)
 summarize()

