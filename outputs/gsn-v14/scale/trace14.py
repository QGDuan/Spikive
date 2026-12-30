"""Attribute historical activation losses to local propagation and seed support."""
from pathlib import Path
import csv,json,os,sys,itertools,statistics
T=Path(os.environ['T']);Z=Path(os.environ['B13']);P=Z/'fresh/metrics'
def read(x):return list(csv.DictReader(x.open(encoding='utf-8-sig')))
if sys.argv[1]=='prepare':
    records={};sets=[]
    for k in ['V12','V13']:
        table=read(P/f'fresh13_{k}_views.csv')
        sets.append({(r['scene'],r['teacher'],r['idx'],r['draw']):r for r in table if r['source']=='1'})
    for key,a in sets[0].items():
        b=sets[1][key];assert a['picked']==b['picked']
        cols=['scene','teacher','target','size','idx','draw','src','x','y','picked']
        records.setdefault(a['scene']+'_'+a['teacher'],[]).append({**{k:a[k]for k in cols},'id12':a['id_sha'],'id13':b['id_sha'],'d_iou':100*(float(b['iou'])-float(a['iou'])),'d_recall':100*(float(b['recall'])-float(a['recall']))})
    assert len(records)==32 and sum(map(len,records.values()))==1200
    (T/'oldprompts.json').write_text(json.dumps(records))
    print('\n'.join(k.replace('_',' ')for k in records))
else:
    rows=[r for f in sorted(T.glob('trace_*.json'))for r in json.loads(f.read_text())]
    assert len(rows)==1200
    with open('old_diagnosis.csv','w',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def report(what,rows):
        total=lambda k:sum(r[k]for r in rows)
        n=total('stop')+total('unreached')+total('wait')
        print(what,len(rows),round(statistics.mean(r['d_recall']for r in rows),1),n,*[round(100*total(k)/max(n,1),1)for k in ['stop','wait','unreached','regained_with_old_query','regained_with_old_local']],total('exact12local'),total('exact13local'))
    print('model target n Δrecall lost stop% wait% unreachable% recoverQuery% recoverLocal% exact12local exact13local')
    report('all',rows)
    for t in ('sam1','sam2','dinov3','radio'):
        a=[r for r in rows if r['teacher']==t and r['size']!='dtu']
        for g in ('large','small'):
            report(t+' '+g,[r for r in a if r['size']==g])
        losses={}
        for r in a:losses.setdefault((r['scene'],r['target']),[]).append(r)
        for key,group in sorted(losses.items(),key=lambda x:sum(r['d_recall']for r in x[1]))[:4]:
            report(t+' '+' '.join(key),group)
