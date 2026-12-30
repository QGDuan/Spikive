"""Run the archived V30Observed implementation with the identical pure XYZ reader.
No files in the old release are changed. Compare every query to the V31 export.
"""
from core31 import *
import model30
from observed import Observed
import csv
# The prior reader normally rereads XYZ from PLY, disallowed in all V31 workers.
# Substitute only the byte-identical current XYZ address reader inside this new process.
model30.scene=scene
@t.inference_mode()
def verify(s):
    baseline=Observed(s)
    known={}
    rows=[]
    for g in ('predictions','extra','reserve','new','new-extra','new-reserve','peak','peak-extra','peak-reserve'):
        p=U/f'metrics/{g}/{s}.json'
        if not p.exists():continue
        test=[z for z in read(p)['events']if z['method']=='V30Observed']
        with np.load(U/f'{g}/{s}.npz')as z:ref=z['V30Observed']
        for row in test:
            seed=row['seed']
            if seed not in known:
                y=baseline.one(seed,'V30')
                known[seed]=(sha(y['ids']),pack(y['ids'],baseline.n))
            ordered,x=known[seed]
            rows.append(dict(group=g,scene=s,seed=seed,q=row['q'],order_equal=ordered==row['sha'],
                             membership_equal=np.array_equal(x,ref[row['q']]),observed=row['observed']))
    print(s,len(rows),sum(not r['membership_equal']for r in rows),flush=True)
    return rows
if __name__=='__main__':
    setup();d=[]
    for s in all_scenes:
        d+=verify(s);t.cuda.empty_cache()
    with (U/'qa/previous.csv').open('w')as h:
        c=csv.DictWriter(h,list(d[0]));c.writeheader();c.writerows(d)
    assert len(d)==660
    assert all(r['order_equal']and r['membership_equal']for r in d)

