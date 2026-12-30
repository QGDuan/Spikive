"""Frozen protocol. Call once before prediction and once after."""
from base import *
from datetime import datetime,timezone
def digest(files):return {str(p.relative_to(R)):hd(p)for p in sorted(files) if p.is_file()and '__pycache__'not in str(p)}
def verify():
 m=read(D/'plan.json');assert m['arms']==ARMS
 for k,v in m['sha'].items():assert hd(R/k)==v,k
 return m
def plan():
 assert not (D/'plan.json').exists() and not list((D/'predictions').glob('*.npz'))
 assert len(list((D/'tokens').glob('*/*.npy')))==480
 assert len(list((D/'metrics/smoke').glob('*.json')))==128
 files=[p for n in ['code','learned','models','optics/map','tokens','graph','metrics/smoke']for p in (D/n).rglob('*')]
 files +=[D/k for k in ['work/step.so','work/distance.so','extract/run.sh','extract/extract.py']]
 for s,t in TAGS:
  k=f'{s}_{t}'
  a,b=[read(D/f'{fold}/{k}.json') for fold in ['models','learned']]
  for key in ['tokens','lookup','train','test','channels','graph']:assert a[key]==b[key]
  assert b['methods']['Instant']['weights'][6]==0
  assert all(a==c or i==6 for i,(a,c)in enumerate(zip(b['methods']['Instant']['weights'],b['methods']['RawLeak']['weights'])))
  assert b['methods']['RawWB']['weights'][6]==0
 m=dict(utc=datetime.now(timezone.utc).isoformat(),primary='RawLeak',arms=ARMS,
  controls='FlatSH receiver-only loss, Instant turns off only history, RawWB train with zero memory, RawLeak joint dual likelihood.',
  rule='Direct full native image encoder rows, no feature transform. 15 train poses only, no masks, groups, response indices, categories or previous model. Own frozen geometry from earlier reconstruction. No per-scene controls. Primary 90 known clicks treated as reanalysis, extra fresh batch if available separately.',
  sha=digest(files))
 save(D/'plan.json',m);print(len(m['sha']),hd(D/'plan.json'))
def final():
 verify();files=[]
 for s,t in TAGS:
  for arm in ARMS:
   k=f'{s}_{t}_{arm}';p=D/f'predictions/{k}.npz';e=D/f'events/{k}.json'
   m=read(e);assert hd(p)==m['prediction_sha']
   with np.load(p) as z:
    assert z['seeds'].tolist()==m['seeds'] and not z['terminal'].any()
    ids=z['ids']
    for a,b,row in zip(z['offsets'],z['offsets'][1:],m['out']):assert sha(ids[a:b])==row['ids']
   files.extend([p,e])
 assert not (D/'predictions.json').exists()
 save(D/'predictions.json',dict(plan=hd(D/'plan.json'),sha=digest(files),utc=datetime.now(timezone.utc).isoformat()))
 print(len(files)//2,'predictions verified')
if __name__=='__main__':
 if '--final'in sys.argv:final()
 elif '--verify'in sys.argv:verify()
 else:plan()
