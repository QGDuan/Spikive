from plus import *
import numpy as np
a=Session()
n=0
for s in read(T/'policy.json')['models']:
 for sub in ['new','new-extra','new-reserve']:
  f=T/f'calibration/{sub}/{s}.json'
  if not f.is_file():continue
  refs=read(f)['records']
  with np.load(T/f'free/{sub}/{s}.npz')as z:v=z['V31']
  for i,r in enumerate(refs):
   def run(mode):
    return a.process('click',dict(scene=s,mode=mode,prompts=[dict(id=r['id'],label=1)]))
   out=run('V31C')
   assert out['sha']==r['sha']and out['calibration']=='Conditional'
   if i==0:
    m=run('V31')
    binary=np.zeros(m['n'],dtype='u1');binary[m['ids']]=1
    assert np.array_equal(np.packbits(binary),v[i])
    assert run('V31R')['calibration']=='ContrastCharge' and run('V31C')['sha']==r['sha']
   n+=1
 print(s,n,flush=True)
assert n==220
a.close()

