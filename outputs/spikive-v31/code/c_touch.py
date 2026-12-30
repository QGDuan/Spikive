"""Audit actual shared single-source V31C event traces on the fixed 28-scene primary panel."""
from plus import *
from core31 import sha,np
out=T/'metrics/csupport'
out.mkdir(exist_ok=True)
x=Session()
for s,ids in read(T/'judge/new-seeds.json').items():
 x.process('warm',dict(scene=s,mode='V31C'))
 log=read(T/f'calibration/new/{s}.json')['records']
 rows=[];blocked=[]
 for q,i in enumerate(ids):
  a=x.active.one(i,check=True)
  assert sha(a['ids'])==log[q]['sha'] and log[q]['id']==i
  rows.append(np.packbits(a['seen']));blocked.append(np.packbits(a['block']))
 np.savez_compressed(out/f'{s}.npz',seen=np.stack(rows),blocked=np.stack(blocked))
 print(s,len(rows),flush=True)
x.close()

