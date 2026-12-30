"""Frozen protocol. Call once before prediction and once after."""
from run import *
from datetime import datetime,timezone
def digest(files):return {str(p.relative_to(R)):hd(p)for p in sorted(files) if p.is_file()and '__pycache__'not in str(p)}
def verify():
 m=read(Y/'plan.json')
 for k,v in m['sha'].items():assert hd(R/k)==v,k
 m=read(D/'plan.json')
 for k,v in m['sha'].items():assert hd(R/k)==v,k
def plan():
 assert not (Y/'plan.json').exists()
 assert len(list((Y/'metrics/smoke').glob('*.json')))==64
 files=[p for n in ['code','models','metrics/smoke','graph']for p in (Y/n).rglob('*')]
 files+=[Y/'work/step.so',D/'plan.json']
 m=dict(utc=datetime.now(timezone.utc).isoformat(),arms=ARMS,primary='Radius',rule='Only scalar synaptic responses from native frozen tokens. Same conditional stimulus model for training + inference. 12 near and 4 reach channels. Span replaces 4 by geometric two-hop chords. Each arm learns all ten coefficients independently. Existing ninety prompts are reanalysis. Hold out a further blind set for Radius.',sha=digest(files))
 save(Y/'plan.json',m);print(len(m['sha']),hd(Y/'plan.json'));verify()
def final():
 verify();files=[]
 for s,t in TAGS:
  for arm in ARMS:
   k=f'{s}_{t}_{arm}';p=Y/f'predictions/{k}.npz';e=Y/f'events/{k}.json'
   m=read(e);assert hd(p)==m['prediction_sha']
   with np.load(p) as z:
    assert z['seeds'].tolist()==m['seeds'] and not z['terminal'].any()
    ids=z['ids']
    for a,b,row in zip(z['offsets'],z['offsets'][1:],m['out']):assert sha(ids[a:b])==row['ids']
   files.extend([p,e])
 assert not (Y/'predictions.json').exists()
 save(Y/'predictions.json',dict(plan=hd(Y/'plan.json'),sha=digest(files),utc=datetime.now(timezone.utc).isoformat()))
 print(len(files)//2,'predictions verified')
if __name__=='__main__':
 if '--final'in sys.argv:final()
 elif '--verify'in sys.argv:verify()
 else:plan()
