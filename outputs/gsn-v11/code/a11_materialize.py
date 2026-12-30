"""Recover historical 32-channel full precision banks for the paired mask-free protocol."""
from pathlib import Path
import argparse
from a11_lineage import raw,global8,E,np

def run(out):
 out.mkdir(exist_ok=True,parents=True)
 for sc in E.SCENES:
  for tag,load in [('F5',raw),('F8',global8)]:
   f=load(sc)
   assert f.dtype==np.dtype('<f4') and f.flags.c_contiguous and f.shape[1]==32
   p=out/f'{tag}_{sc}.bin'
   if not p.exists():
    with p.open('xb') as fp:f.tofile(fp)
   g=np.memmap(p,dtype='<f4',mode='r')
   assert E.sha(g)==E.sha(f)
   print(p,len(f),E.sha(f),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('output',type=Path,help='P11_TMP, read existing or create missing files')
 run(p.parse_args().output)
