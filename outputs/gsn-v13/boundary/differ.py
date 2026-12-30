"""Paired diagnostics on previously evaluated clicks only. Never imported by training."""
from fields import *
import csv
def review(t,items):
    def get(name):
        rows=[r for r in csv.DictReader((root.parent/f'metrics/p11_W12{name}_views.csv').open(encoding='utf-8-sig')) if r['source']=='True'and r['click']=='0'and r['direction']=='A'and r['teacher']==t]
        rows.sort(key=lambda r:(r["scene"],int(r["idx"]),int(r["view"])))
        return np.array([r['scene']+'_'+r['name']for r in rows]),np.array([[float(r[u])for u in ('iou','precision','recall','n')] for r in rows])
    names,old=get('')
    scores=[get(i) for i in items]
    assert all(np.array_equal(names,x[0]) for x in scores)
    tested=np.stack([x[1] for x in scores],axis=0)
    avg=np.mean(tested[:,:,0]-old[None,:,0],0)
    for i in np.argsort(avg):
        if abs(avg[i])<.025:continue
        print(t,names[i], round(avg[i]*100), *(round(100*x)for x in old[i,:3]),'→',*(round(100*x)for x in tested[:,i,0]),'n',int(old[i,3]),'→',*[int(x)for x in tested[:,i,3]])
for t in os.environ.get('BF_TEACHERS','dinov3 radio').split():review(t,sys.argv[1:])
