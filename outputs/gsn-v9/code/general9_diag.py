"""Compare proposal and physical evidence. Never read test polygons."""
from general9_anchor import *
import audit8 as audit
def diagnose(sc):
    z=None;rows=[]
    for t in T:
        z=load(sc,t,'fixed',z)
        seeds=get_seeds(sc,t)
        labels,alpha=z.prompts(seeds)
        labels2,ind=Anchor9(z,'D')(seeds)
        assert np.array_equal(labels,labels2)
        p=z.f.c[:,np.maximum(seeds,0)].T/255.
        for q,ix in enumerate(seeds):
            x=alpha[q];y=ind[q];vis=p[q]
            q0=ev.tasks(sc)[q]
            count=vis.sum()
            rate=x.sum()/max(y.sum(),1.e-8)
            eff=(x.sum())**2/max((x*x).sum(),1.e-8)
            effective=(y.sum())**2/max((y*y).sum(),1.e-8)
            value=x.sum()/max(x.max(),1.e-8)
            rows.append(dict(teacher=t,**q0,seed_id=ix,vis=count,rate=rate,eff=eff,ind_eff=effective,alpha=x.sum(),ind=y.sum(),peak=x.max(),ratio=value))
        z.prompts=None
    audit.save_csv(TMP/f'plot_{sc}.csv',rows)
def combine():
    rows=[]
    for sc in SC:rows.extend(ev.read_csv(TMP/f'plot_{sc}.csv'))
    assert len(rows)==1608
    audit.save_csv(MET/'general9_cameras.csv',rows)
if __name__=='__main__':
    if sys.argv[1:]!=['combine']:
        for s in sys.argv[1:]or SC:diagnose(s)
    combine()
