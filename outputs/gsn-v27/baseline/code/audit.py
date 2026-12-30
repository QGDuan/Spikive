"""Fixed-coefficient interventions on historical SAM2 blind seeds only. No fitting and no scores."""
import ctypes as C
import csv
import replay as r
from replay import B,X,N,H,O,SCENES,read,write,sha,hd,prior,np,os
os.sched_setaffinity(0,{7})
src=r.check_src();r.init()
rr=r.rr
rr.lib.ablate.argtypes=[C.c_void_p,C.c_int,C.c_double];rr.lib.ablate.restype=None
names=['b','sim','sur','G','w0','w1','rho','k0','k1','width']
rows=[];cases=[]
def change(net,index,value):rr.lib.ablate(net.net,index,value)
def eq(x,y):
 for k in ('n','same','cross','touched','waves'):assert x[k]==y[k],(k,x[k],y[k])
 for k in ('ids','touch'):assert np.array_equal(x[k],y[k]),k
def run(s):
 k=s+'_sam2';seeds=prior(s)
 verified=read(B/f'metrics/selfcheck/{k}_Radius.json')
 prev=read(B/f'metrics/selfcheck/{k}_F25.json')
 record=rr.loaded(s,'sam2');net=rr.Field(record,'Radius')
 _,_,flags,_,g=record[1]
 syn=net.refs[-3];has=flags>0
 incoming=(syn>0).any(1);outgoing=np.zeros(net.n,bool);outgoing[g[syn>0]]=True
 assert not incoming[~has].any() and not outgoing[~has].any()
 assert verified['weights']==net.par and verified['xyz']==prev['xyz']
 ply=read(O/f'gsn-v14/ply/{s}/sam2.json');assert prev['arrays']['f']==ply['feature_sha']
 out=dict(scene=s,n=len(has),no_observation=int(sum_np(~has)),no_incoming=sum_np(~incoming),no_outgoing=sum_np(~outgoing),
          observed_no_in=sum_np(has&~incoming),observed_no_out=sum_np(has&~outgoing),observed_isolated=sum_np(has&~outgoing&~incoming),
          **dict(zip(names,net.par)),F25_G=prev['weights'][3],F25_rho=prev['weights'][4],
          F25_encoder=ply.get('backbone'),F25_projection=ply.get('projection'),Radius_encoder=verified['encoder'],Radius_tap=verified['tap'])
 rows.append(out)
 try:
  with np.load(H/f'predictions/{k}_Radius.npz') as old:
   for q,seed in enumerate(seeds):
    y=net.click(seed);plain=net.click(seed,bound=False);eq(y,plain)
    assert np.array_equal(y['ids'],old['ids'][old['offsets'][q]:old['offsets'][q+1]])
    assert np.array_equal(y['touch'],old['touched_bits'][q])
    vals={k:y[k] for k in ('n','touched','cross','same','positive')}
    case=dict(scene=s,q=q,**vals)
    for mode,i in [('G0',3),('rho0',6)]:
     change(net,i,0.)
     z=net.click(seed);unbounded=net.click(seed,bound=False)
     change(net,i,net.par[i]);eq(z,unbounded)
     assert z['cross']==0
     if mode=='G0':assert z['same']==z['positive']
     added=np.setdiff1d(z['ids'],y['ids'],assume_unique=True).size
     removed=np.setdiff1d(y['ids'],z['ids'],assume_unique=True).size
     assert len(y['ids'])+added-removed==len(z['ids'])
     case[mode+'_count']=z['n'];case[mode+'_added']=added;case[mode+'_removed']=removed
     case[mode+'_changed']=int(bool(added+removed))
    eq(y,net.click(seed));cases.append(case)
 finally:net.close()
def sum_np(a): return int(np.count_nonzero(a))
for s in SCENES:run(s)
for name,data in [('parameters',rows),('interventions',cases)]:
 with (B/'metrics'/f'{name}.csv').open('w',newline='') as stream:
  w=csv.DictWriter(stream,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
geom={k:sum(row[k] for row in rows) for k in ('n','no_observation','no_incoming','no_outgoing','observed_no_in','observed_no_out','observed_isolated')}
tests={k:sum(row[k]for row in cases)for k in cases[0] if k not in ('scene','q')}
summary=dict(historical_only='V26 radius_fresh SAM2',old_queries=len(cases),geometry=geom,tests=tests,script=hd(B/'code/audit.py'),verified=src)
write(B/'metrics/audit.json',summary)
print(geom);print(tests)
