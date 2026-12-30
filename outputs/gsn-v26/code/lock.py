"""Seal learned operators before reference evaluation. Changes invalidate every run."""
from paths import *
from datetime import datetime,timezone
def digests(files):
 return {str(p.relative_to(R)):sha(p.read_bytes())for p in sorted(files)if p.is_file()and '__pycache__' not in str(p)}
def archived():
 files=['gsn-v14/code/web12.cjs','gsn-v14/ray/decode12.js','gsn-v14/ray/boot12.js','gsn-v14/ray/data10/manifest.json','gsn-v18/ray/worker18.js']
 return {p:sha((O/p).read_bytes())for p in files}
def verify():
 d=read(R/'metrics/plan.json')
 for k,h in d['sha'].items():assert h==sha((R/k).read_bytes()),k
 assert d['archived']==archived()
 return d
def seal():
 from run import ARMS
 p=R/'metrics/plan.json'
 assert not p.exists() and not (R/'judge/reference.csv').exists() and not list((R/'predictions').glob('*.npz'))
 assert len(read(R/'metrics/refit_check.json'))==32
 assert len(list((R/'metrics/mechanism').glob('*_F26.json')))==32
 files=[p for n in ['code','models','ref24/code','ref24/models','metrics/mechanism']for p in (R/n).rglob('*')]
 files +=[R/k for k in ['metrics/refit_check.json','metrics/fit.json','metrics/field.json','objects/query26.csv','objects/lock.json','judge/seeds.csv','work/contact.so']]
 plan=dict(utc=datetime.now(timezone.utc).isoformat(),primary='F26',baseline='F25',secondary='F24',
  reference='U14 is a separate external 2D-informed historical reference. Never imported into learning, selection or prediction of new arms.',
  arms=ARMS,ablation='Frozen interventions: add bridge, activate jointly learned synaptic row, add contextual receptor bias and subtractive inhibition, add divisive conductance. No per-arm refits.',
  rule='Per-encoder and per-field independent, fixed own frozen feature and geometry for F25 and V26, no mask training or scene tuning. F24 historical shared RGB adjacency. SAM2 after method freeze only.',
  metric='Scene/encoder/object/click/view macro over all in-frame transfers. Fully occluded compositing with 0.5 coverage. Strict, source, small, large, first, new whole reported as additional subsets. No seed reselection.',
  sha=digests(files),archived=archived())
 write(p,plan);print(len(plan['sha']),sha(p.read_bytes()))
def final():
 from run import ARMS
 plan=verify();assert plan['arms']==ARMS
 files=[]
 for s,t in TAGS:
  for arm in ARMS:
   key=f'{s}_{t}_{arm}'
   f=R/f'predictions/{key}.npz';e=R/f'metrics/events/{key}.json'
   meta=read(e)
   assert meta['prediction_sha']==sha(f.read_bytes())
   with np.load(f)as q:
    assert [o['seed']for o in meta['out']]==q['seeds'].tolist()
    assert all(sha(q['ids'][a:b])==o['ids']for o,a,b in zip(meta['out'],q['offsets'],q['offsets'][1:]))
   files.extend([f,e])
 p=R/'metrics/predictions.json';assert not p.exists()
 write(p,dict(utc=datetime.now(timezone.utc).isoformat(),plan=sha((R/'metrics/plan.json').read_bytes()),sha=digests(files)))
 print('sealed predictions',len(files)//2)
if __name__=='__main__':
 if '--verify' in sys.argv:verify()
 elif '--final' in sys.argv:final()
 else:seal()
