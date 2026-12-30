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
 assert not p.exists()
 assert len(read(R/'metrics/verify24.json')['reproduced'])==32
 assert len(list((M/'receiver').glob('*.json')))==32
 assert len(list((R/'metrics/mechanism').glob('*_F25.json')))==32
 assert not (R/'judge/reference.csv').exists()
 assert not list((R/'predictions').glob('*.npz'))
 files=[p for n in ['code','models','ref24/code','metrics/stranded'] for p in (R/n).rglob('*')]
 files+=[R/name for name in ['metrics/verify24.json','metrics/origin.json','judge/seeds.csv','objects/query25.csv','objects/wide/query25.csv','objects/tracks25.csv','objects/wide/tracks25.csv','ref24/assets/metrics/plan.json','ref24/metrics/pool.json']]
 plan=dict(utc=datetime.now(timezone.utc).isoformat(),primary='F25',baseline='F24',reference='U14 is a separate external 2D-informed historical reference. Never imported into F25 training or prediction.',arms=ARMS,
           rule='All encoders trained separately using fixed own xyz, features, contact graph. Shared legacy RGB graph for controlled F24, Addr25, Harm25, Scale25. Own25 and F25 rebuild all stages on the exact per-model PLY. Uniform hyperparameters. SAM 2.1 L mask only after freeze for scoring.',
           metrics='Scene/encoder/object/click/view macro on all in-frame transfer views. Whole-scene alpha compositing >= 0.5. Separate source and strict. Additional wider viewpoints separate. One 3-D seed and a single ordered final ID set per method and source. Keep failed picks.',
           sha=digests(files),archived=archived())
 write(p,plan);print(len(plan['sha']),sha(p.read_bytes()))
if __name__=='__main__':
 if '--verify' in sys.argv:verify()
 else:seal()
