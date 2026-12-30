"""Paired SAM1 native readout estimates using the same prompts, web experiments scored separately."""
from a11_tables import *
labels=['E0','E1','EB','U0','L0','U1','J1','JA','UA','UP','R1','R2','R3']
runs={k:index(read(met/f'u11_{k}_bi_views.csv'))for k in labels}
for q in keys:
 ref=a['U0symmetric'][q]
 for k,r in runs.items():
  assert all(ref[t]==r[q][t]for t in ('gt_px','picked','x','y','source','view','size'))
  if k=='U0':assert all(ref[t]==r[q][t]for t in ('sha256','fp','fn','n','iou'))
out=[]
for k,r in runs.items():
 for name,sub in tracks.items():
  x=np.array([float(r[j]['iou'])for j in sub])
  y=np.array([float(runs['U0'][j]['iou'])for j in sub])
  d=y-x
  row=dict(method=k,group=name,n=len(x),iou=x.mean(),u0=y.mean(),gain=d.mean(),
       wins=int((d>1.e-10).sum()),ties=int((np.abs(d)<=1.e-10).sum()),losses=int((d<-1.e-10).sum()),
       lower='',upper='',env_n='')
  if name in ('all','small','large','five','B'):
   ids=np.array(['room' if key[0]=='lounge'else key[0]for key in sub])
   uniq=np.unique(ids);n=len(uniq)
   pairs=np.array([[d[ids==u].sum(),(ids==u).sum()]for u in uniq])
   values,count=pairs[np.array(list(product(range(n),repeat=n)))].sum(1).T
   row['lower'],row['upper']=np.quantile(values/count,[.025,.975]);row['env_n']=n
  out.append(row)
write(met/'a11_native.csv',out)
