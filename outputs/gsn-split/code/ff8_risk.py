"""Secondary exploration: correct camera count and low-gradient label noise.

For independent equal-variance gradients g_v = mu + eps_v the moment
approximation to inter-fold cosine is
rho = tau / sqrt((tau + 1/10) (tau + 1/5)), tau = ||mu||² / E||eps||².
Invert for tau, then use tau / (tau+1/15) for the full-view linear shrinkage.
Occlusions and shared image bias can violate the simplifying assumptions.
"""
from ff8 import *
def wiener(rho):
    a,b=1./10.,1./5.
    r=rho.clamp(0,1)
    u=(a+b)*r.square()+r*((a-b)**2*r.square()+4*a*b).sqrt()
    return u/(u+2*(1-r.square())/15.)

def train_risk():
    torch.set_num_threads(2)
    data={s:supervised(s,True)for s in plan}
    rows=[]
    for fold in dict.fromkeys(group(sc)for sc in plan):
        source=[s for s in plan if group(s)!=fold]
        target=[s for s in plan if group(s)==fold]
        mean,std,const,model=train_fn(source,data)
        write_npz(OUT/f'models/{fold}_risk.npz',mean=mean.numpy(),std=std.numpy(),intercept=const.numpy(),
                  W=model[0].weight.numpy(),b=model[0].bias.numpy(),V=model[2].weight.numpy(),bias=model[2].bias.numpy(),
                  train=source,features=FEATURES,validation=target)
        for sc in target:
            assert sc not in source
            s,c=stats(sc);a=s.sum(0)
            x,prior=features(a,c,15)
            pred=model((x-mean)/std).clamp(0,1)
            pred=torch.where(gradmag(a)>0,pred,0.)
            impact=wiener(pred).numpy().astype('f2')
            with np.load(OUT/f'updates/{sc}.npz')as f:
                plain=wiener(torch.from_numpy(f['learned'].astype('f4'))).numpy().astype('f2')
            assert np.isfinite(impact).all() and np.isfinite(plain).all()
            write_npz(OUT/f'updates/{sc}_risk.npz',scene=sc,model=fold,wiener=plain,impact=impact)
            val,y,base,weight=data[sc]
            held=model((val-mean)/std).clamp(0,1)
            row=dict(scene=sc,group=fold,trained_on=','.join(source),samples=len(y))
            for k,role in enumerate(('geom','color')):
                row[role+'_wiener']=plain[:,k].astype('f4').mean()
                row[role+'_impact']=impact[:,k].astype('f4').mean()
                for name,guess in [('analytic',base),('mlp',held),('constant',const.expand_as(held))]:
                    row[role+'_'+name+'_weighted_mse']=float((weight[:,k]*(guess[:,k]-y[:,k]).square()).mean())
            print(row,flush=True);rows.append(row)
    write(ROOT/'metrics/ff8_risk_fit.csv',rows)

def evaluate_risk():
    assert len(read(ROOT/'metrics/ff8_risk_fit.csv'))==8
    t=Teacher6(next(iter(plan)));project=Path(t.cfg['project'])
    sys.path[:0]=[str(project),str(project/'libs')]
    S,driver=device();rows=[]
    for sc in plan:
        with tempfile.TemporaryDirectory(dir=WORK)as folder:
            extra=eval_one(sc,S,Path(folder),('v5',)+EXTRA)
        rows+=read(OUT/f'{sc}_views.csv')
        rows+=[r for r in extra if r['method']!='v5']
        gc.collect();torch.cuda.empty_cache()
    assert len(rows)==18*len(ARMS+EXTRA)
    write(ROOT/'metrics/ff8_views.csv',rows)
    summary()
if __name__=='__main__':
    if sys.argv[1]=='fit':train_risk()
    elif sys.argv[1]=='evaluate':evaluate_risk()
    else:raise ValueError('fit | evaluate')
