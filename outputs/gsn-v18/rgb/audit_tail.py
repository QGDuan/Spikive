"""Measure update tails and visibility for the primary arm. Never used to choose an arm."""
from pack18 import *
from scipy.special import expit
def audit():
    check_lock();rows=[]
    for s in SCENES:
        for t in FIELDS:
            h,x=ply(R.parent/f'ply/{s}/{t}.ply')
            y0,q,info=read_model(s,t,h,x)
            y=apply_delta(q,y0)
            assert digest(h,y)==info['results']['R18']['ply_sha']
            step=np.abs(y[:,6:9]-y0[:,6:9]).max(1)*.28209479177387814
            active=step>0;v=step[active];alpha=expit(x[:,54])
            largest=step.argmax()
            rows.append(dict(scene=s,teacher=t,n=len(x),changed=len(v),p50=np.quantile(v,.5),p95=np.quantile(v,.95),
                             p99=np.quantile(v,.99),p999=np.quantile(v,.999),max=v.max(),max_row=int(largest),
                             alpha_at_max=alpha[largest],over1=int(np.sum(v>1.)),over255=int(np.sum(v>1/255.)),
                             max_times_peak=(step*alpha).max()))
    dump(BASE/'metrics/tails.csv',rows)
    print(sum(r['over1']for r in rows),sum(r['over255']for r in rows),sum(r['changed']for r in rows),max(rows,key=lambda r:r['max']))
if __name__=='__main__':audit()
