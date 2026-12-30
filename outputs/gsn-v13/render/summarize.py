"""Compute paired statistics from full worker outputs. Run from any folder."""
from pathlib import Path
import csv, json, hashlib, statistics
from collections import Counter
here=Path(__file__).resolve().parent
metrics=here/'metrics'
def load(name):return json.loads((metrics/(name+'.json')).read_text())
def med(vals):return statistics.median(vals)
def p95(vals):
    s=sorted(vals);x=.95*(len(s)-1);i=int(x)
    return s[i]+(s[min(i+1,len(s)-1)]-s[i])*(x-i)
records=[]
fp=load('footprint')
assert len(fp)==8 and all(r['old']['active']==r['new']['active'] and r['old']['valid']==r['new']['valid'] for r in fp)
frozen=None
for name,n in (('desktop',160),('compact',40),('single',40),('unsupported',8)):
    doc=load(name)
    assert doc['end'] and len(doc['records'])==n
    assert all(a['new']['sha']==a['old']['sha'] and a['new']['ids']==a['old']['ids'] for a in doc['records'])
    print(name,n,Counter(a['lanes'] for a in doc['records']))
    if not frozen:frozen=doc['workers']
    assert frozen==doc['workers']
    rows=doc['records']
    assert len(set(a['sc'] for a in rows))==8
    for group,subset in [
        ('all',rows),
        ('initial',[a for a in rows if a['yaw']==0]),
        ('orbit',[a for a in rows if a['yaw']==.39]),
        ('zoom',[a for a in rows if a['size']==5]),
        ('dc',[a for a in rows if not a['sh']]),
        ('subset',[a for a in rows if a['iso']]),
        *((sc,[a for a in rows if a['sc']==sc and a['yaw']==0]) for sc in sorted(set(a['sc']for a in rows)))
    ]:
        if not subset:continue
        st={'profile':name,'group':group,'n':len(subset),'faster':sum(a['new']['wall']<a['old']['wall'] for a in subset)}
        for rev in ('old','new'):
            for k in ('wall','draw','cpu_ms'):
                vals=[a[rev][k] for a in subset]
                st[f'{rev}_{k}_median']=round(med(vals),3)
                st[f'{rev}_{k}_p95']=round(p95(vals),3)
            st[f'{rev}_core_pct']=round(100*med(a[rev]['cpu_ms']/a[rev]['wall'] for a in subset),1)
        records.append(st)
        if group in ('all','initial','orbit','zoom','dc','subset'):
            print(group,*[st[k] for k in ['n','faster','old_wall_median','new_wall_median','old_cpu_ms_median','new_cpu_ms_median','old_core_pct','new_core_pct']])
with (metrics/'summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(records[0]))
    writer.writeheader();writer.writerows(records)
geo,motion=load('geometry'),load('motion')
assert len(geo)==32 and len(motion)==72 and len(load('stress')['tests'])==96
print('geometry',*[round(med(row[k]for row in geo),2)for k in ['old','new']])
print('motion',*[round(med(row[k]for row in motion),3)for k in ['main','mainNew','wall']])
p=metrics/'checksums.sha256'
with p.open('w')as f:
    for name in sorted([x for x in here.glob('*')if x.is_file() and x.suffix in ('.js','.cjs','.py','.sh')]+[x for x in metrics.glob('*')if x.suffix in ('.json','.csv')]):
        print(hashlib.sha256(name.read_bytes()).hexdigest(),str(name.relative_to(here)),sep='  ',file=f)
