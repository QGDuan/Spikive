"""Post-hoc scoring; no labels are passed to the real-time engine."""
from pathlib import Path
import numpy as np,csv,json
D=Path(__file__).resolve().parent
N=D.parent;Z=N.parent/'gsn-v18'
def read(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
def save(file,rows):
    with (D/file).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
boot=json.loads((Z/'ray/boot12.js').read_text().split('=',1)[1].strip().rstrip(';'))
truth={}
for a in read(Z/'studio/sem-clicks.csv'):
    key=(a['scene'],a['idx'],a['name'])
    assert truth.setdefault(key,a['target'])==a['target']
refs=read(N/'eval/query19.csv')
records=[];states=[]
for f in sorted((D/'traces').glob('*.json')):
    packet=json.loads(f.read_bytes());m=packet['state'];s,t,tag=[m[k]for k in ('scene','teacher','method')]
    x=[r for r in refs if r['scene']==s]
    native=json.loads((N/'metrics/proof'/f.name).read_bytes())
    assert m['ply']==native['model']['ply'] and m['unit']==native['trace']['unit']
    events=packet['count']
    for r,q,off in zip(packet['rows'],x,native['trace']['rec'],strict=True):
        assert (r['x'],r['y'],r['view'])==(int(q['x']),int(q['y']),int(q['src']))
        target=truth[s,q['idx'],q['name']]
        names=[boot['classes'][str(j)]['zh']for j in r['top']]
        if r['observed']:
            events+=1
            assert r['forward']==events and len(names)==5 and r['predicted']==names[0]
        else:assert not r['forward'] and not names
        r.update(match_seed=int(off['seed']==r['seed']),match_ids=int(off['sha']==r['ids']))
        row=dict(scene=s,teacher=t,method=tag,q=q['q'],target=target,name=q['name'],size=q['size'],
                 right=int(bool(target)and r['predicted']==target),top3=int(target in names[:3]),**r)
        records.append(row)
    states.append(m)
assert len(states)==64 and len(records)==2400
save('models.csv',states);save('results.csv',records)
rows=[]
for tag in ['U18','U19']:
    for t in ['all','sam1','sam2','dinov3','radio']:
        rr=[r for r in records if r['method']==tag and (t=='all'or r['teacher']==t)]
        labels=sum(bool(r['target'])for r in rr)
        def total(k):return sum(r[k]for r in rr)
        row=dict(method=tag,teacher=t,clicks=len(rr),labeled=labels,top1=total('right')/labels,top3=total('top3')/labels,
              seed_matches=total('match_seed'),ordered_matches=total('match_ids'),calls=sum(r['forward']>0 for r in rr),
              over100=sum(r['elapsed']>100 for r in rr),cpu_pct=100*total('cpu')/total('elapsed'))
        for k in ('ray','instance','propagation','pooling','mlp','linear','classification','elapsed','cpu'):
            for a in [50,95,99,100]:row[k+str(a)]=np.percentile([r[k]for r in rr],a)
        rows.append(row)
        if t=='all':print({k:round(v,5)if isinstance(v,float)else v for k,v in row.items()if not any(k.endswith(str(x))for x in [50,99,100])or k.startswith(('over','elapsed'))})
save('summary.csv',rows)

