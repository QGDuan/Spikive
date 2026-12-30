"""Repeat the cold segmentation protocol for both forked checkpoint continuations."""
import bridge6 as t
from table6 import *
import time
BASE=ROOT/'steady/paired';t.DEST=ROOT/'experiment/forks'
def report(final):
 total=0;seen=0
 for sc in t.SCENES:
  if not all((t.DEST/f'{sc}_{arm}.csv').exists()for arm in ('reset','preserved')):
   if final:raise ValueError(sc)
   continue
  a,b=[read(t.DEST/f'{sc}_{arm}.csv') for arm in ('reset','preserved')]
  meta=[json.loads((t.DEST/f'{sc}_{arm}.json').read_text())for arm in ('reset','preserved')]
  for k in ['views','model','nclicks']:assert meta[0][k]==meta[1][k]
  for k in ['src','x','y','idx','view','click','gt_px','direction']:assert [q[k]for q in a]==[q[k]for q in b]
  total+=len(a);seen+=meta[0]['nclicks']
 if final:assert total==761 and seen==402
 if total:write(ROOT/'metrics/fork_bridge6.csv',summary(t.DEST))
if __name__=='__main__':
 if sys.argv[1]=='report':report(True)
 else:t.measure(*sys.argv[1:])
