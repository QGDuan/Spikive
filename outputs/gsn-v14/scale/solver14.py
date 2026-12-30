"""Re-run archived L-BFGS-B fits on original PLY and decoded geometric topology.
Read the optimizer iteration count independently from convergence limit."""
import numpy as np,json,hashlib,csv,sys,os
from pathlib import Path
from history14_ui import decoded
here=Path(__file__).resolve().parent
v=here.parents[1]/'gsn-v13'
sys.path.insert(0,str(v.parent/'gsn-v12'/'code'))
import time12
time12.PLY=v/'ply';time12.ADJ=Path(os.environ['T'])
ray=v/'ray'
pack=json.loads((ray/'boot12.js').read_text().split('window.BOOT=')[1].split(';')[0])['packs']
opt=time12.minimize
def intercept(*a,**kw):
    fit=opt(*a,**kw);size.update(nit=fit.nit,nfev=fit.nfev,reason=fit.message)
    return fit
time12.minimize=intercept
rows=[]
for sc in time12.SCENES:
    order=decoded(ray,pack[sc+'-gs'],'order')
    z=decoded(ray,pack[sc+'-geo'],'adj').reshape(-1,12)
    q=np.arange(len(order))[:,None]+((z>>1).astype('i8')^-(z&1).astype('i8'))
    adj=np.empty_like(z)
    adj[order]=order[q]
    binary=time12.ADJ/f'{sc}.adj'
    adj.tofile(binary)
    for t in time12.TEACHERS:
        ref=json.loads((v/f'models/time12/{sc}_{t}.json').read_text())
        assert time12.digest(adj)==ref['adj_sha']
        size={}
        r=time12.run((sc,t,ref['receivers'],False))
        keys=['feature_sha','adj_sha','xyz_sha','held_task_sha','q_train_sha','q_hold_sha','train','valid']
        assert all(r[k]==ref[k] for k in keys)
        err=max(abs(a-r[b]) for a,b in zip(ref['w'],('bias','prior','cos','gain','decay')))
        assert err<1.e-8,(sc,t,err)
        rows.append(dict(scene=sc,teacher=t,**size,max_param_diff=err,**{k:r[k]for k in keys}))
    binary.unlink()
with (here/'solver14.csv').open('w',encoding='utf-8-sig')as out:
 w=csv.DictWriter(out,list(rows[0]));w.writeheader();w.writerows(rows)
