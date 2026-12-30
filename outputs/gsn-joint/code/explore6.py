from scalebatch import load_aligned
from stage5 import OUT
import csv,numpy as np,sys
def view(sc):
 p,f=load_aligned(sc,archive=True,arm='relief',gate='shared')
 db=csv.DictReader((OUT/'metrics/archive_replay_relief.csv').open(encoding='utf-8-sig'))
 for z in db:
  if z['scene']!=sc or z['click']!='0' or z['direction']!='A':continue
  i=int(z['seed']);t=f.posterior(i)
  a=p.branch(i,False)[0];b=p.branch(i,True)[0];r=p.router.choose(i,a,b);j=f.click(i,b if r else a,direct=True)
  tr=f.trace()
  print(sc,z['idx'],i,'actual',z['n'],'local,relay,candidate,direct',len(a),len(b),tr['candidate_n'],len(j['uncoupled']),r,tr['route'],'views/mass',np.round([tr['effective'],tr['top_support'],p.trust[i]/255],2))
  if (sc,z['idx'])in [('scan97','0'),('truck','7'),('bonsai','0'),('scan24','0')]:
   v=f.winner[:,i];l=f.offset+v
   print('by view conf, q, mass, relmass, att',np.array([f.c[:,i]/255,f.quality[l],f.mass[l],t[2],t[1]]).T.round(2))
if __name__=='__main__':
 for sc in sys.argv[1:]:view(sc)
