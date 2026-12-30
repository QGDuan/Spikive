"""Recover remaining linear radiance detail on natively calibrated training sensors."""
from colour import refine
from held import measure
from native import native
from base34 import *
def on_sensor(s):
 cfg=read(H/f'qa/native/train/{s}.json')
 for i,x,c in native(s):
  assert dict(c,hash_out=sha(x))==cfg[str(i)]
  yield i,x,c
if __name__=='__main__':
 settings()
 for s in dtu:
  refine(s,'surface','sensor',on_sensor)
  torch.cuda.empty_cache()
  measure(s,'sensor',True)
  measure(s,'surface',False,True)
  measure(s,'sensor',False,True)
  torch.cuda.empty_cache()
