"""One identical train-only color solve on each of the 12 high-frame-count maps.
W and B, XYZ, opacity, SH1–3, radii, rotations, sampler IDs and features remain bit-exact."""
from colour import refine
from held import measure
from base34 import *
def run():
 settings()
 todo=order.copy()
 while todo:
  for s in todo.copy():
   if not (directory(s,'surface')/'done.json').is_file():continue
   refine(s,'surface','surface_dc')
   torch.cuda.empty_cache()
   measure(s,'surface_dc',True)
   torch.cuda.empty_cache()
   todo.remove(s)
  if todo:time.sleep(5)
if __name__=='__main__':run()
