"""Collapse V15 development clicks into paired metrics. Does not train anything."""
from fit import SC,MODELS,L,R,read,sha,np
from collections import Counter
import csv
def rowset(kind):
    file=R/('native.edge'+kind+'.csv')
    rows=list(csv.DictReader(file.open(encoding='utf-8-sig')))
    methods=['U14','U15','Lnative','Lstatic','Lplain','Lcomplete']
    count=1200 if not kind else 1060
    assert Counter(x['method']for x in rows)=={m:count for m in methods}
    keys=['iou','precision','recall','f2','biou','edge_leak','edge_miss']
    data={m:[x for x in rows if x['method']==m]for m in methods}
    for a,b in zip(data['U14'],data['Lnative']):
        assert all(a[c]==b[c]for c in ('scene','teacher','size','idx','click'))
        assert all(abs(float(a[c])-float(b[c]))<1e-10 for c in keys)
    for group in ['all','main','small','large','dtu',*MODELS,*SC]:
        for m in ['U14','U15','Lstatic','Lplain','Lcomplete']:
            subset=[r for r in data[m]if group in ('all',r['size'],r['scene'],r['teacher'])or(group=='main'and r['size']!='dtu')]
            assert subset
            row={'projection':'other' if kind else 'source','group':group,'condition':m,'n':len(subset)}
            for c in keys:row[c]=float(np.mean([float(r[c])for r in subset]))
            yield row
if __name__=='__main__':
    scores=[r for k in ('','cross')for r in rowset(k)]
    with (L/'dev_metrics.csv').open('w',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(scores[0]));writer.writeheader();writer.writerows(scores)
    print('OK old replay and U14 reference identical for all 2260 observations')
