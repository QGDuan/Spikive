"""Only after the prediction lock, reproject the same memberships to the held-out V31 cameras."""
from pathlib import Path
import os,sys,json,hashlib,time
import numpy as np,pandas as pd
T=Path(__file__).resolve().parent
V=T.parents[1]/'spikive-v31'
def guard(event,args):
 if event!='open':return
 p,mode,flags=args
 if not isinstance(p,str):return
 p=Path(p).absolute()
 if (flags&(os.O_WRONLY|os.O_RDWR)) and '/outputs/'in str(p)and not p.is_relative_to(T):raise PermissionError(str(p))
 if '/spikive-v32/'in str(p)and not p.is_relative_to(T):raise PermissionError(str(p))
sys.addaudithook(guard)
def hd(p):return hashlib.sha256(p.read_bytes()).hexdigest()
fixed=json.loads((T/'sealed.json').read_bytes())
assert len(fixed)==31 and all(hd(T/p)==v for p,v in fixed.items())
sys.path.insert(0,str(V/'code'))
import study_score as score
score.M=T/'work/paired'
score.modes=['SpectrumCompress','Conditional','Receiver','First','Late','Offset','RestoreB','Signed']
score.torch.cuda.set_per_process_memory_fraction(2910*2**20/score.torch.cuda.get_device_properties(0).total_memory)
dest=score.M/'new';dest.mkdir(exist_ok=True,parents=True)
raw=pd.read_csv(T/'event-public.csv')
old=pd.read_csv(V/'receiver/pulse_audit.csv').query('panel=="new"')
initial=pd.read_csv(V/'calibration/pulse_audit.csv').query('panel=="new"')
for mode,prior in [('Conditional',initial),('Receiver',old)]:
 m=raw[raw.arm==mode].merge(prior,on=['scene','i','id','n','first'],validate='1:1')
 assert len(m)==162 and m.hash.eq(m.sha).all()
for s in score.common.seeds:
 with np.load(T/f'work/public/{s}.npz')as r, np.load(V/f'free/new/{s}.npz')as a, np.load(V/f'calibration/new/{s}.npz')as b, np.load(V/f'receiver/new/{s}.npz')as c:
  assert np.array_equal(b['Conditional'],r['Conditional']) and np.array_equal(c['Receiver'],r['Receiver'])
  table=dict(r)
  table['SpectrumCompress']=a['V31']
  np.savez(dest/f'{s}.npz',**table)
assert not (dest/'views.csv').exists()
score.panel('new',score.common,'','current')
views=pd.read_csv(dest/'views.csv')
assert len(views)==304*len(score.modes)
baseline=pd.read_csv(V/'receiver/paired/new/views.csv')
matches=views.merge(baseline,on=['scene','arm','view','i','tp','fp','fn'],validate='1:1')
assert len(matches)==3*304
pt=views.groupby(['arm','scene','i','name','size'],as_index=False)[['iou','precision','recall']].mean()
pt=pt.merge(raw,on=['arm','scene','i'],validate='1:1')
pt.to_csv(T/'probes.csv',index=False)
piv=pt.pivot(index=['scene','i'],columns='arm',values=['n','hash','first','tick_hash'])
assert (piv['first']['Late']==piv['first']['Receiver']).all()
assert (piv['first']['First']==piv['first']['Offset']).all()
summary=[]
for group in ['all','small','medium','large']:
 s=pt if group=='all'else pt[pt['size']==group]
 z=s.groupby(['arm','scene'])[['iou','precision','recall','n','first','last']].mean()
 for arm in score.modes[1:]:
  q=z.loc[arm]
  p=s[s.arm==arm].set_index(['scene','i'])
  ref=piv.loc[p.index]
  equal=int((ref['hash'][arm]==ref['hash']['Receiver']).sum())
  assert (p['hash']==ref['hash'][arm]).all()
  summary.append(dict(group=group,arm=arm,scenes=len(q),points=len(p),**q.mean().to_dict(),same_output_as_receiver=equal))
df=pd.DataFrame(summary);df.to_csv(T/'interventions.csv',index=False)
print(df[df.group=='all'].round(5).to_string(index=False))
print('Peak MiB',score.torch.cuda.max_memory_reserved()//2**20)

