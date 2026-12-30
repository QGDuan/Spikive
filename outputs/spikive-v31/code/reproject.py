"""Reproject the production member sets on the final color version, compare with pre-DC RGB."""
from pathlib import Path
import sys,os
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'judge'));os.chdir(root/'judge')
import judge31_ext as e
from judge31_ext import *
import pandas as pd
e.FINAL=e.FINAL.parent/'color'
dest=root/'metrics/projection'
dest.mkdir(exist_ok=True,parents=True)
active=pd.read_csv(root/'metrics/liveC/query.csv').set_index(['panel','scene','mode','q'])
names={'V31':'V31','Instant':'V31Instant','Short':'V31Short'}
@torch.inference_mode()
def panel(tag,mod):
 add=''if tag=='main'else tag
 prefix='new'+('-'+add if add else'')
 home=D/add
 target=dest/tag;target.mkdir(exist_ok=True)
 measurements=pd.read_csv(root/f'study/{prefix}/views.csv').query('arm=="ContrastCharge"').set_index(['scene','i','view'])
 additional=pd.read_csv(root/f'calibration/paired/{prefix}/views.csv').query('arm=="Conditional"').set_index(['scene','i','view'])
 records=[]
 for s in mod.seeds:
  file=target/f'{s}.npz'
  net,cols,optics=optical(s,'current')
  if s.startswith('d_'):assert optics==read(root/f'studio/proof/optical/{s}.json')['ply']
  arms={}
  with np.load(root/f'free/{prefix}/{s}.npz')as z:
   for mode in names:arms[mode]=z[mode]
  with np.load(root/f'study/{prefix}/{s}.npz')as z:arms['V31R']=z['ContrastCharge']
  with np.load(root/f'calibration/{prefix}/{s}.npz')as z:arms['V31C']=z['Conditional']
  studies=read(root/f'study/{prefix}/{s}.json')
  for mode,candidate in [('V31','SpectrumCompress'),('V31R','ContrastCharge')]:
   data=[m for m in studies if m['mode']==candidate]
   for i,m in enumerate(data):assert active.loc[(tag,s,mode,i),'sha']==m['sha']
  refs={(int(a['i']),int(a['view']),a['arm']):a for a in rows(home/f'eval/current/{s}.csv') if a['arm']in names.values()}
  out={}
  for v in sorted({k[1]for k in refs}):
   c=mod.C[s,v];n=np.prod(c['size']);items={k[0]for k in refs if k[1]==v}
   pred=projection(net,cols,c,{(k,i):a[i]for k,a in arms.items()for i in items})
   with np.load(home/f'references/{s}_{v}.npz')as r:
    for i in sorted(items):
     row=refs[i,v,'V31']
     ref=r[row['x']+'_'+row['y']][int(row['k'])]
     assert sha(ref)==row['ref'] and sha(pred['coverage'])==row['visible']
     for k in arms:
      sig=sha(pred[k,i])
      if k in names:assert sig==refs[i,v,names[k]]['mask']
      else:out[f'{k}_{i}_{v}']=pred[k,i]
      stat=measure(pred[k,i],ref,pred['coverage'],n)
      if k in ('V31R','V31C') and not int(row['source']):
       old=(measurements if k=='V31R'else additional).loc[s,i,v]
       assert (stat['tp'],stat['fp'],stat['fn'])==(old.tp,old.fp,old.fn)
      records.append(dict(panel=tag,scene=s,i=i,view=v,source=int(row['source']),mode=k,ply_sha=optics,member_sha=active.loc[(tag,s,k,i),'sha'],mask_sha=sig,**stat))
  np.savez_compressed(file,**out)
  del net,cols
  gc.collect();torch.cuda.empty_cache()
  print(tag,s,len(records),flush=True)
 return records
if __name__=='__main__':
 rows_all=[]
 for name,m in [('main',e.common),('extra',e.extra_common),('reserve',e.reserve_common)]:rows_all+=panel(name,m)
 f=pd.DataFrame(rows_all);assert len(f)==618*5 and int(f.source.sum())==220*5
 f.to_csv(dest/'production.csv',index=False);print('PASS',len(f),'projections',f.scene.nunique(),'scenes')

