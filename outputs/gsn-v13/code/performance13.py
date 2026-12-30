"""Summarize matched V12 and V13 localhost browser tests."""
import csv,json,statistics,sys
from pathlib import Path
M=Path(__file__).resolve().parents[1]/'metrics'
j=json.loads((M/('qa12_perf_'+sys.argv[1]+'.json')).read_text())
assert not j['errors'] and j['schemasAtStart']==j['schemasAtEnd']
a,b=[[r for r in j['results']if r['rev']==k] for k in (12,13)]
key=lambda r:(r['phase'],r['sc'],r['t'],r['trial'],r['mbps'])
assert list(map(key,a))==list(map(key,b)) and len(a)==30*j['trials']
out=[]
for phase in dict.fromkeys(r['phase']for r in a):
    pairs=[(x,y)for x,y in zip(a,b) if x['phase']==phase]
    row={'phase':phase,'n_each':len(pairs)}
    for name in ('ready','complete','afterRelease','drawMs','maxGap','blocking','bytes'):
        valid=[(x[name],y[name])for x,y in pairs if x[name]!=None and y[name]!=None]
        if not valid:continue
        for col,k in enumerate((12,13)):row[f'V{k}_{name}']=round(statistics.median(x[col] for x in valid),2)
        row['better_'+name]=sum(y<x for x,y in valid)
        row['paired_'+name]=len(valid)
    out.append(row)
    print(phase,len(pairs),*[f"{name} {row.get('V12_'+name)} -> {row.get('V13_'+name)}" for name in ('ready','complete','afterRelease','maxGap') if 'V12_'+name in row])
if 'orbit' in [x['phase']for x in out]:print('release samples',[x.get('paired_afterRelease')for x in out if x['phase']=='orbit'])
with (M/'performance13.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)))
    w.writeheader();w.writerows(out)
