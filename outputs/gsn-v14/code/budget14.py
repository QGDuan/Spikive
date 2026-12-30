"""Paired convergence test. Do not alter any shipping parameters."""
import time12 as opt
from time12 import *
def case(job):
 s,t=job
 ref=json.loads((DEST/(s+'_'+t+'.json')).read_bytes())
 r=[];num=[]
 for it in (200,2000):
    def inspect(fun,start,**kw):
        kw['options']['maxiter']=it
        if it>200:kw['options'].update(ftol=1.e-14,gtol=1.e-9,maxls=80)
        z=minimize(fun,start,**kw);num.append([z.nit,z.nfev,*z.x]);return z
    opt.minimize=inspect
    x=opt.run((s,t,ref['receivers'],False))
    for k in ('q_train_sha','q_hold_sha','held_task_sha','adj_sha','feature_sha'):assert ref[k]==x[k],k
    r.append(x)
 w=np.array(num)
 assert np.allclose(w[0,2:],ref['w'],rtol=1.e-6,atol=1.e-6)
 a,b=r
 out=dict(scene=s,teacher=t,steps=int(w[0,0]),tight_steps=int(w[1,0]),db=float(abs(w[0,2:]-w[1,2:]).max()),base=a['bce'],tight=b['bce'],delta=b['bce']-a['bce'],accuracy=a['correct'],tight_accuracy=b['correct'],hold=a['valid'],feature=ref['feature_sha'])
 pp=ROOT/'models/tight14';pp.mkdir(exist_ok=True);(pp/(s+'_'+t+'.json')).write_text(json.dumps(out|dict(w=w[1,2:].tolist())))
 return out
if __name__=='__main__':
 with ProcessPoolExecutor(4)as pool:rows=list(pool.map(case,[(s,t)for s in SCENES for t in TEACHERS]))
 with (ROOT/'metrics/budget14.csv').open('w')as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 print('nit',min(x['steps']for x in rows),max(x['steps']for x in rows),'tight',min(x['tight_steps']for x in rows),max(x['tight_steps']for x in rows),'max loss change',max(abs(x['delta'])for x in rows),'mean',np.mean([x['delta']for x in rows]))
