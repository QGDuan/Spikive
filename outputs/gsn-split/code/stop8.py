"""Independent MLP trained with cross-camera, surface-weighted raw membership.
No selector weights or predictions are used as the training target.
"""
from base8 import *
import train6 as fit6
import torch
def probes(z,path):
 f=z.f
 def proposal(seeds):
  # Equal mix of noisy analytical proposals and teacher-forced proposals.
  # Independent of the learned selector's weights and validation scores.
  lbl,a=j.Decoder.prompts(z,seeds)
  raw=(np.arange(len(seeds))%2!=0)
  key=f.winner[:,seeds[raw]].T
  lbl[raw]=key
  a[raw]=(f.c[:,seeds[raw]].T/255.)*f.quality[key+f.offset]
  return lbl,a
 z.prompts=proposal
 j.probe(z.sc,dest=path,decoder=z)
 assert z.frozen_sha==j.digest(f.f)
def train_gate(name,native=False):
 key=name+('_native'if native else '')
 path=TMP/'fit'/key;dest=MODELS/key
 for p in path,dest:p.mkdir(exist_ok=True,parents=True)
 fit6.MODEL=fit6.MET=dest;fit6.TMP=path
 for sc in plan:
  if (path/f'train6_{sc}.npz').is_file():continue
  z=open_scene(sc,name,native)
  meta=dict(teacher=name,scene=sc,width=z.f.f.shape[1],semantics=z.frozen_sha,rank=z.f.rank,
            graph=j.digest(z.p.remote),tokens=j.digest(z.p.buf),surface=j.digest(z.surface),window=j.digest(z.p.model[0]),cameras=plan[sc]['train'])
  (dest/f'surface_{sc}.json').write_text(json.dumps(meta))
  probes(z,path)
  del z;gc.collect()
 # Cross-fit on two complementary subsets of the 15 TRAINING observations.
 # Keep targets even if the selected candidate has NO evidence, as long as the
 # reference raw camera labels are observed. Do not train to copy our selector.
 x,t,val=fit6.samples(event=True)
 mask=t[:,19]>0
 x,t,val=x[mask].contiguous(),t[mask].contiguous(),val[mask].contiguous()
 # fit6.fit weights foreground by conf*coverage*support and regresses coverage.
 # Use the other fold's raw forward vote (v.3), surface (v.19) and hit (v.16).
 t[:,13]=t[:,3];t[:,23]=t[:,19];t[:,20]=t[:,16];t[:,8]=t[:,2]
 fit6.fit('joint',x,t,val)
 (dest/'joint.bin').replace(dest/'stop.bin')
 (dest/'joint.json').replace(dest/'stop.json')
 print('done',key,flush=True)
if __name__=='__main__':train_gate(sys.argv[1],'native'in sys.argv)
