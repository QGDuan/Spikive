from joint6 import *
import eval6,time,csv
from perf5 import save
def run(sc,methods=ARMS,dest=TMP/'pred'):
 dest.mkdir(exist_ok=True,parents=True)
 ids=eval6.tasks(sc);seeds=[i['seed'] for i in ids]
 v5=[r for r in eval6.read_csv(OUT/'metrics/archive_replay_relief.csv')if r['scene']==sc]
 net=Decoder(sc)
 trace=[];check=[];packed={}
 for m in methods:
  v=net.clicks(seeds,m)
  for q,y in enumerate(v):
   z=ids[q];h=digest(y)
   if m=='v5':assert h==v5[q]['sha256']
   assert y[0]==seeds[q] and len(np.unique(y))==len(y)
   if m!='v5':
    assert sum(net.trace[q][:,0])+1==len(y)
    for i,(a,b) in enumerate([[1,0],*net.trace[q]]):
     trace.append(dict(**z,method=m,wave=i,accepted=a,rejected=b))
   check.append(dict(**z,method=m,n=len(y),sha256=h))
  packed[m+'__offsets']=np.r_[0,np.cumsum([len(x)for x in v])]
  packed[m+'__ids']=np.concatenate(v)
  print(sc,m,sum(map(len,v)),[len(x)for x,z in zip(v,ids)if z['click']==0 and z['direction']=='A'],flush=True)
 save(dest/f'trace_{sc}.csv',trace);save(dest/f'ids_{sc}.csv',check)
 np.savez(dest/f'{sc}.npz',**packed)
if __name__=='__main__':
 for s in sys.argv[1:]or SCENES:run(s)
