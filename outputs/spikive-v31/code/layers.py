"""Test layer choice on old camera pairs. Never feed the old reconstruction or targets to the picker."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from baseline import *
from paired import H,cloud,project,pairs,asnew
import time
def resolve(s,c,arm,verify=False):
 result=subprocess.check_output(['node',str(T/'raypick/receptor.cjs')],input=json.dumps(dict(scene=s,arm=arm,rays=c,verify=verify)).encode())
 return json.loads(result)
def check(args):
 s,tag,arm=args
 f=tag[2:];q=js(Q/f'paired/inputs/{f}.json')['queries'];cam=pairs.get(f)
 rays=[dict(cam[r['src']]['new'],x=r['x'],y=r['y'])for r in q]
 res=resolve(tag,rays,arm,True)
 reg=js(H/f'paired/registration/{f}.json')
 x=cloud(s);y=cloud(tag)
 rows=[]
 for i,(a,r,c) in enumerate(zip(q,res['picks'],rays)):
  if arm=='old':assert r['peak']==a['hit'],(tag,r,a)
  if a['hit']<0:continue
  orig=a['original_id']
  loc=np.array(reg['rotation'])@x[orig,:3]*reg['scale']+np.array(reg['translation'])
  z=lambda pt:np.array(c['R'][-3:])@pt+c['T'][2]
  for v in csvread(V/'metrics/centers.csv'):
   if v['scene']!=s or int(v['q'])!=a['q']:continue
   d=cam[int(v['target'])]
   src=asnew(d,project(x,orig,d['old']))
   for key,j in r.get('scores',{'chosen':-1}).items():
    v2=project(y,j,d['new'])
    rows.append(dict(scene=s,q=a['q'],view=v['target'],arm=arm,method=key,orig=orig,id=j,hit=a['hit'],
     rel_z=abs(z(loc)-z(y[j,:3]))/z(loc)if j>=0 else np.nan,px=float(np.linalg.norm(src-v2)),obs=r.get('obs',0),peak_obs=r.get('prior',0)))
 save(T/f'metrics/history/{s}_{arm}.json',res)
 return rows
if __name__=='__main__':
 todo=[(d['scene'],d['tag'],a)for d in csvread(V/'metrics/geometry.csv')for a in sys.argv[1:]if a=='old' or Path((_sp_data + '/spikive-v31'),a,d['tag'],'sam2.json').exists()]
 with ProcessPoolExecutor(4)as pool:raw=sum(pool.map(check,todo),[])
 table(T/f'metrics/layers_{sys.argv[1]}.csv',raw)
 for arm in sys.argv[1:]:
  for s in ['room','horse','all']:
   for name in ['peak','observed','depth','center','median','support','chosen']:
    u=[r for r in raw if (s=='all'or r['scene']==s)and r['arm']==arm and r['method']==name]
    if not u:continue
    z=np.array([r['px'] for r in u])
    print(arm,s,name,len(z),*[round(t,2) for t in (np.median(z),np.mean(z),np.percentile(z,90),np.mean(z<=5)*100)],flush=True)

