"""Prelocked two-trace supplement; same reference and ray geometry as confirmation."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parent/'eval'
J=root.parents[1]/'confirm/judge'
sys.path.insert(0,str(J))
import project,score,aggregate,protocol,shutil
from protocol import SCENES,read,js,write,digest
cfg=protocol.locked()
assert all(digest(root.parent/k)==h for k,h in js(root.parent/'metrics/predictions.json')['sha'].items())
cfg['primary']='Trace';cfg['arms']=['Trace','TraceShared','TraceSum']
qs=protocol.queries();sd=protocol.seeds();cs=protocol.cameras()
project.configure()
refs=score.references()
score.references=lambda:refs
score.E=project.E=root
score.PRED=project.PRED=root.parent/'predictions'
for s in SCENES:
 project.project(cfg,s,'sam2',qs,sd,cs)
 project.gc.collect();project.torch.cuda.empty_cache()
extra=score.records(cfg)
base=[r for r in read(J/'views.csv')if r['method']in ['F25','Radius','Dual','Pair']]
write(root/'views.csv',base+extra)
cfg['arms']=['F25','Radius','Dual','Pair','Trace','TraceShared','TraceSum']
shutil.copyfile(J/'source_sizes.csv',root/'source_sizes.csv')
aggregate.E=root
aggregate.aggregate(aggregate.pd.read_csv(root/'views.csv'),cfg)
