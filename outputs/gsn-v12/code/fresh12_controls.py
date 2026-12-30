"""Compare the 32 end-of-group controls (excluded from scoring) to old-ray replays."""
from fresh12_sample import HIST,OUT,ROOT,sha,csvread,table,json
rows=[]
for tag,path in (('V11',HIST/'metrics/p11_W11release_views.csv'),('V12',OUT/'p11_W12_views.csv')):
    archived=csvread(path)
    old={(r['scene'],r['teacher']):r for r in archived if r['source']=='True' and r['click']=='0' and r['direction']=='A' and r['idx']=='0'}
    assert len(old)==32
    web=json.loads((OUT/f'fresh12_web_{tag}.json').read_text())
    if tag=='V12':assert web['hash']==(ROOT/'logs/fresh12_final.sha').read_text().strip()
    for entry in web['replays']:
        k=(entry['scene'],entry['teacher']);q=entry['control'];r=old[k]
        assert (q['view'],q['x'],q['y'])==tuple(int(r[s])for s in ('src','x','y'))
        out=dict(revision=tag,scene=k[0],teacher=k[1],view=q['view'],x=q['x'],y=q['y'],picked=q['seed'],
                 same_pick=int(q['seed']==int(r['picked'])),same_ordered_ids=int(q['sha']==r['sha256']),
                 web_sha=q['sha'],ref_sha=r['sha256'],file=path.name)
        rows.append(out)
    print(tag,len(web['replays']),sum(r['same_ordered_ids']for r in rows if r['revision']==tag),'ordered ID matches')
(OUT/'fresh12_controls.csv').write_bytes(table(rows))
assert len(rows)==64 and all(r['same_pick']and r['same_ordered_ids']for r in rows)
