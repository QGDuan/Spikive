"""Replay the original training arrivals at the locked parameters. Inspection only, no optimizer or masks."""
from candidate import *
import csv
@t.inference_mode()
def diagnose(s):
    path=C0/f'models/{s}.json'
    assert hd(path)==read(C0/'freeze.json')['models'][s]
    cfg=read(path);f=cfg['models'][NAME];m=f['parameters']
    e=scene(s)
    assert e.lock==cfg['source']
    a,b=Receiver(e,A),Receiver(e,H)
    probe=init(a);probe['context']=0.
    r,trace=acquire(e,probe,NAME,(a,b),cpu(e.g),0,32,320)
    assert trace==cfg['trace']
    correction=t.cat([(b if ep['sub']==A else a).delta[ep['seed']].expand(ep['rows']) for ep in trace['seeds']]).double()
    plan=r['y']+correction+teach(r)['latent']-.5
    v=r['drop'];w=r['held']/r['ref_sd']
    q0=t.sigmoid(plan)
    q=t.sigmoid(plan-w)
    assert abs(float(q.mean())-f['mean_target'])<1.e-8
    params=gpu(np.asarray([m[k]for k in KEYS+['inhibit']]))
    u=full_logit(params,r)
    p=t.sigmoid(u)
    assert float((u>=0).double().mean())==f['pred_positive']
    lm=m['inhibit'];h=1.e-5
    def objective(d):
        return (t.nn.functional.softplus(u-d*v)-q*(u-d*v)).mean() + .5*(lm+d)**2/len(v)
    old=((q0-p)*v).mean()
    shift=((q-q0)*v).mean()
    grad=((q-p)*v).mean()+lm/len(v)
    finite=(objective(h)-objective(-h))/(2*h)
    assert abs(float(grad-finite))<1.e-7
    first=r['tick']==1
    # Baseline attraction after removing the mean S difference per seed.
    def corr(x,y):
        return float(t.corrcoef(t.stack((x,y)))[0,1])
    row=dict(scene=s,rows=len(v),inhibit=lm,grad=float(grad),gradient_baseline=float(old),
        gradient_teacher_shift=float(shift),finite_difference=float(finite),forward_difference=float((objective(h)-objective(0))/h),
        curvature=float((v*v*p*(1-p)).mean())+1./len(v),drop_corr=corr(v,r['held']),
        contact_corr=corr(r['x']-r['c'],r['y']),residual_corr=corr(v,q-p),
        predicted=float(p.mean()),held_origin=float(q0.mean()),held_competition=float(q.mean()),
        d_launch=float(((q-p)*v)[first].mean()),d_late=float(((q-p)*v)[~first].mean()))
    print(s,row['grad'],t.cuda.max_memory_reserved()//2**20,flush=True)
    return row
if __name__=='__main__':
    setup()
    t.cuda.set_per_process_memory_fraction(3300*2**20/t.cuda.get_device_properties(0).total_memory)
    rows=[]
    for s in all_scenes:
        rows.append(diagnose(s));t.cuda.empty_cache()
    with (C0/'diagnostic.csv').open('w')as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
