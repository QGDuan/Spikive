"""Diagnostic controls for using a proposal's predicted Dice twice.
Mode 8 uses only the observed co-visibility at the receiver. Mode 9 requires
a shared visible observation; probability is supplied entirely by the learned gate.
"""
from base8 import *
from fast8 import Selector
import ctypes as ct
import subprocess,tempfile
@functools.lru_cache(None)
def conditional(width):
 src=(j.HERE/'code/pulse6.cpp').read_text()
 assert src.count('unobserved*=1.f-z.a*c;')==src.count('if(mode==7)')==1
 src=src.replace('unobserved*=1.f-z.a*c;','unobserved*=1.f-z.conf*c;').replace('if(mode==7)','if(mode==8)value=p*info[0]-.5f; if(mode==9 && x[15]<=0)value=-1; if(mode==7)')
 with tempfile.TemporaryDirectory()as tmp:
  tmp=Path(tmp);(tmp/'core.cpp').write_text(src)
  subprocess.run(['g++',f'-DFEATURE_WIDTH={width}','-O3','-std=c++17','-march=native','-fno-strict-aliasing','-fopenmp','-fPIC','-shared',str(tmp/'core.cpp'),'-o',str(tmp/'core.so')],check=True)
  lib=ct.CDLL(str(tmp/'core.so'))
  for method in ('open6','infer6','close6'):
   fn=getattr(lib,method);base=getattr(j.native(width=width),method)
   fn.argtypes=base.argtypes;fn.restype=base.restype
  return lib
def change(z):
 z.lib.close6(z.ptr);z.ptr=None;z.lib=conditional(z.f.f.shape[1])
 z.ptr=z.lib.open6(z.p.remote.ctypes.data,z.p.buf,z.p.model.ctypes.data,z.surface.ctypes.data,z.f.f.ctypes.data,z.threads)
def go(name,native):
 key=name+('_native'if native else '')
 dest=MODELS/key
 for sc in plan:
  z=open_scene(sc,name,native)
  assert z.frozen_sha==json.loads((dest/f'surface_{sc}.json').read_text())['semantics']
  z.params['joint']=np.fromfile(dest/'stop.bin','<f4')
  change(z)
  z.prompts=Selector(z,dest)
  for m,mode in [('visible',8),('learned',9)]:
   run(z,key+'_'+m,False,mode=mode)
  del z;gc.collect()
if __name__=='__main__':go(sys.argv[1],'native'in sys.argv)
