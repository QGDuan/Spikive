"""Seal the trained operators before the retrospective run and IDs before scoring."""
from paths import *
from datetime import datetime,timezone
def digests(files):
 return {str(p.relative_to(R)):sha(p.read_bytes())for p in sorted(files)if p.is_file()and '__pycache__' not in str(p)}
def verify(name):
 d=read(R/'metrics'/f'{name}.json')
 for k,h in d['sha'].items():assert h==sha((R/k).read_bytes()),k
 return d
def commit(name):
 p=R/'metrics'/f'{name}.json'
 if p.exists():verify(name);return
 d={'time':datetime.now(timezone.utc).isoformat()}
 if name=='plan':
  d.update(primary='F24',baseline='U14 / native V18-W14',other=['Direct24','Wide24'],
    rule='Remove all 2D prompt responses and image regions. Direct24 uses cosine gate only, F24 replaces W and indices by purely 3D 24-step diffusion, Wide24 uses 128 steps with same indices. No RGB, object anchors, reference images, segmentation labels or target prompts at fit. No scene-specific choices.',
    cohort='Retrospective V19 coordinates, 8 scenes, 4 frozen fields, 60 objects x 5 single clicks per teacher. Known benchmark. Same native geometry and ray. Fixed ordered set across cameras. All in-frame and strict separately.',
    metrics='Whole-frame visible alpha mass >= 0.5 vs archived SAM2.1 Large top-scored single click on source and target camera. Prior fixed contour secondary. Camera then prompt then teacher then object. No teacher fusion. Report both misses and spill. No selection by score.',
    sha=digests([p for n in ['code','models','protocol','cameras']for p in (R/n).rglob('*')]))
 elif name=='ids':
  verify('plan')
  for a in ('Direct24','F24','Wide24'):
   assert len(list((R/'predictions'/a).glob('*.npz')))==32
  d['sha']=digests([R/'metrics/plan.json',*(R/'predictions').rglob('*')])
 else:raise ValueError(name)
 write(p,d);print(name,len(d['sha']),sha(p.read_bytes()),flush=True)
if __name__=='__main__':commit(sys.argv[1])
