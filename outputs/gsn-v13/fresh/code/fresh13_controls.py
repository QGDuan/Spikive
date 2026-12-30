"""Check unscored historical controls in the same browser against full regressions."""
import sys,json
from fresh13_sample import ROOT,HIST,OUT,sha,csvread,table
from pathlib import Path
rows=[]
current=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT.parent/'metrics/p11_W13_views.csv'
for tag,path in (('V12',HIST/'metrics/p11_W12_views.csv'),('V13',current)):
    archived=csvread(path)
    old={(r['scene'],r['teacher']):r for r in archived if r['source']=='True' and r['click']=='0'and r['direction']=='A'and r['idx']=='0'}
    assert len(old)==32
    web=json.loads((OUT/f'fresh13_web_{tag}.json').read_text())
    assert web['hash']==(ROOT/'logs'/f'{tag}.lock').read_text().strip()
    for entry in web['replays']:
        k=(entry['scene'],entry['teacher']);q=entry['control'];r=old[k]
        assert (q['view'],q['x'],q['y'])==tuple(int(r[s]) for s in ('src','x','y'))
        out=dict(revision=tag,scene=k[0],teacher=k[1],view=q['view'],x=q['x'],y=q['y'],picked=q['seed'],
                 same_pick=int(q['seed']==int(r['picked'])),same_ordered_ids=int(q['sha']==r['sha256']),
                 web_sha=q['sha'],ref_sha=r['sha256'],file=path.name)
        rows.append(out)
    print(tag,len(web['replays']),sum(r['same_ordered_ids']for r in rows if r['revision']==tag),'ordered control ID matches')
assert len(rows)==64 and all(r['same_pick']and r['same_ordered_ids']for r in rows)
(OUT/'fresh13_controls.csv').write_bytes(table(rows))
