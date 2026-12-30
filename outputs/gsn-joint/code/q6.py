"""Same co-observation and frozen graph, including two no-new-MLP controls."""
from predict6 import *
from table6 import read,write,summary

def study(sc):
 dst=TMP/'factor';dst.mkdir(exist_ok=True)
 d=Decoder(sc);q=eval6.tasks(sc);seeds=[r['seed']for r in q]
 packed={};rows=[]
 ref=[r for r in read(HERE/'metrics/ids6.csv')if r['scene']==sc and r['method']=='observed']
 for m,k in [('joint',1),('base',1),('surface',1),('boundary',1),('joint',6),('joint',7)]:
  v=d.clicks(seeds,m,mode=k)
  name=m+'_q' if k==1 else ('vote_q' if k==6 else 'vote')
  if name=='joint_q':assert [digest(a)for a in v]==[r['sha256']for r in ref]
  packed[name+'__offsets']=np.r_[0,np.cumsum([len(x)for x in v])]
  packed[name+'__ids']=np.concatenate(v)
  for a,b in zip(v,q):rows.append(dict(**b,method=name,n=len(a),sha256=digest(a)))
  print(sc,name,sum(map(len,v)),flush=True)
 save(dst/(sc+'.csv'),rows)
 np.savez(dst/f'{sc}.npz',**packed)
if __name__=='__main__':
 if 'report'in sys.argv:
  result=summary(HERE/'experiment/factor')
  write(HERE/'metrics/factor6.csv',result)
  write(HERE/'metrics/factor_ids6.csv',[r for sc in SCENES for r in read(TMP/'factor'/(sc+'.csv'))])
 else:
  for sc in sys.argv[1:] or SCENES:study(sc)
