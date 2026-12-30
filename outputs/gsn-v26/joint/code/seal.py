from extra import *
from lock import verify as check_base,digests
from datetime import datetime,timezone
def utc():return datetime.now(timezone.utc).isoformat()
def verify():
 check_base();d=read(J/'plan.json')
 assert d['arms']==ARMS
 for k,h in d['sha'].items():assert h==sha((R/k).read_bytes()),k
def seal():
 assert not (J/'plan.json').exists()and not list((J/'predictions').glob('*npz'))
 check_base()
 files=[p for n in ['code','models','mechanism']for p in (J/n).rglob('*')]
 files+=[J/'fit.json',R/'metrics/plan.json',R/'judge/seeds.csv']
 assert len(list((J/'mechanism').glob('*_DendWB.json')))==32
 write(J/'plan.json',dict(utc=utc(),arms=ARMS,primary='JointWB',secondary='DendWB',controls=['GlobalB','PairW','F25','F26'],
  rule='Requested follow-up after primary model lock. No primary scores used. All 90 paired stimuli. Four separate frozen-field fits, no 2D information. Common surface contacts, fixed codes and readout. Compare unrestricted scalar intercept, addressed current only, joint centred receiver shift and addressed current, then learn fast vs integrating response.',
  tags=32,sha=digests(files)))
 print('sealed',sha((J/'plan.json').read_bytes()),flush=True)
def final():
 verify();files=[]
 for s,t in TAGS:
  for arm in ARMS:
   key=f'{s}_{t}_{arm}';f=J/f'predictions/{key}.npz';e=J/f'events/{key}.json'
   meta=read(e)
   assert meta['prediction_sha']==sha(f.read_bytes())
   with np.load(f)as q:
    assert [o['seed']for o in meta['out']]==q['seeds'].tolist()
    assert all(sha(q['ids'][a:b])==o['ids']for o,a,b in zip(meta['out'],q['offsets'],q['offsets'][1:]))
   files.extend([f,e])
 p=J/'predictions.json';assert not p.exists()
 write(p,dict(utc=utc(),plan=sha((J/'plan.json').read_bytes()),sha=digests(files)))
 print('sealed predictions',len(files)//2)
if __name__=='__main__':
 if '--verify'in sys.argv:verify()
 elif '--final'in sys.argv:final()
 else:seal()
