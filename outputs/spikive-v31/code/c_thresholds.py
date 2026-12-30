"""Post-freeze false negatives. Nested optical ceilings are interventions on support, not additional inference."""
from pathlib import Path
import sys,os,time,csv,gc
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'judge'));os.chdir(root/'judge')
from judge31 import *
import pandas as pd
M=root/'metrics/touchC'
target=pd.read_csv(root/'metrics/projection/production.csv').query('panel=="main" & mode=="V31C" & source==0').set_index(['scene','i','view'])
assert len(target)==304
def publish(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.with_suffix('.part').open('w')as out:
  f=csv.DictWriter(out,fieldnames=list(rows[0]));f.writeheader();f.writerows(rows)
 p.with_suffix('.part').replace(p)
@torch.no_grad()
def inspect(s):
 f=M/f'{s}.csv'
 if f.exists():return
 with np.load(root/f'metrics/csupport/{s}.npz')as a:seen=a['seen'];blocked=a['blocked']
 with np.load(root/f'calibration/new/{s}.npz')as a:fired=a['Conditional']
 assert np.all((fired&~seen)==0)and not (blocked&fired).any()
 assert np.all((blocked&~seen)==0)
 net,cols,plysha=optical(s,'current')
 use=[r for r in rows(f'eval/current/{s}.csv')if r['arm']=='V31'and int(r['source'])==0]
 assert use and all(r['ply_sha']==plysha for r in use)
 result=[]
 with np.load(f'eval/current/{s}.npz')as saved:
  for r in use:
   i=int(r['i']);v=int(r['view']);c=common.C[s,v];w,h=c['size'];n=w*h
   cam=score.camera(c)
   for k,a in enumerate([seen[i],seen[i]&~blocked[i],fired[i]]):
    cols[:,k]=torch.as_tensor(bits(a,len(cols)),device='cuda')
   frame=score.render(cam,net,pipe,bg,override_color=cols)
   S,N,F=frame['render'].flatten(1).cpu().numpy();del frame
   assert sha(np.packbits(F>=.5))==target.loc[s,i,v].mask_sha
   assert np.all(F<=N+1.e-6) and np.all(N<=S+1.e-6)
   C=bits(saved[r['visible']],n)
   with np.load(f'references/{s}_{v}.npz')as ref:
    z=ref[r['x']+'_'+r['y']][int(r['k'])];assert sha(z)==r['ref']
    R=bits(z,n)
   assert np.all(~(S>=.5)|C)
   categories=[~C,C&(S==0),C&(S>0)&(S<.5),(S>=.5)&(N<.5),(N>=.5)&(F<.5),F>=.5]
   obs={k:int((mask&R).sum())for k,mask in zip(['uncovered','no_touch','weak_touch','voltage_ceiling','subthreshold','hit'],categories)}
   assert sum(obs.values())==int(r['area'])and obs['hit']==int(target.loc[s,i,v].tp)
   result.append(dict(scene=s,i=i,view=v,name=r['name'],size=r['size'],area=int(r['area']),**obs))
 publish(f,result)
 print(s,len(result),flush=True)
def summarize():
 d=pd.concat([pd.read_csv(p)for p in sorted(M.glob('*.csv'))],ignore_index=True)
 assert d.scene.nunique()==28 and len(d)==304
 keys=['uncovered','no_touch','weak_touch','voltage_ceiling','subthreshold','hit']
 d[keys]=d[keys].div(d.area,axis=0)
 rows=[]
 for k in ['all','small','medium','large','d_room','d_Horse','d_Train','d_bicycle','d_dtu_15','d_dtu_23','d_Barn','d_scan24']:
  q=d if k=='all'else d[(d['size']==k)|(d.scene==k)]
  if q.empty:continue
  p=q.groupby(['scene','i'])[keys].mean()
  r=p.groupby('scene').mean().mean()
  assert abs(sum(r)-1)<1.e-6
  rows.append(dict(group=k,scenes=q.scene.nunique(),points=len(p),views=len(q),**r.to_dict()))
 publish(M.parent/'touchC.csv',rows)
if __name__=='__main__':
 for s in sorted(common.seeds):
  inspect(s);gc.collect();torch.cuda.empty_cache()
 summarize()

