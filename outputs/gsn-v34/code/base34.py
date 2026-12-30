"""Single frozen reference set, isolated from the published directory. No access to prompts."""
from pathlib import Path
import sys, math
H=Path(__file__).resolve().parents[1]; N=H.parent/'gsn-v33'
sys.path.insert(0,str(N/'code'))
from reobserve import *
from fast import fast
T=B.parent/'gsn-v34'
sources=sorted(p.name[2:] for p in (N/'current').glob('d_*'))
dtu=[s for s in sources if s not in order]
assert len(dtu)==8 and len(sources)==20
def baseline(s):return N/'current'/('d_'+s)
def frames(s,train=True,extra=False):
 q=read(baseline(s)/'input.json')
 ids=sorted(q['train'] if train else q['held']+(q['unused'] if extra else []))
 assert not set(q['train'])&set(q['held']+q['unused'])
 if s in order:
  p,z=op.prepare(s,train)
  def get(i):return op.sensor(s,z[i],q['max_width'])
 else:
  p,cams=op.read_plan(s);raw=op.calibrated(s,cams,p,ids)
  def get(i):return raw[i][1:]
 with ThreadPoolExecutor(max_workers=5) as ex:
  for i,(im,c) in zip(ids,ex.map(get,ids)):
   assert c['view']==i
   if train:
    cc=q['cameras'][str(i)]
    assert all(cc[k]==c[k]for k in ['K','size','R','T'])
    assert sha(im)==cc['rgb_sha']
   yield i,im,c
def settings():
 cv2.setNumThreads(1);torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.46)
def directory(s,arm):return T/arm/s
