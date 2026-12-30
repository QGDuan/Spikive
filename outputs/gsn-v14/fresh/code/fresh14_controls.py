"""Read-only controls. Query one historical reference after novel positions in each worker."""
import sys,json
from fresh14_sample import ROOT,STORE,OUT,sha,csvread,table
from pathlib import Path
def controls():
    rows=[]
    for rev in ('12','13','14'):
        path=STORE/f'gsn-v{rev}/metrics/p11_W{rev}_views.csv'
        tag='V'+rev
        archived=csvread(path)
        old={(r['scene'],r['teacher']):r for r in archived if r['source']=='True' and r['click']=='0'and r['direction']=='A'and r['idx']=='0'}
        assert len(old)==32
        web=json.loads((OUT/f'fresh14_web_{tag}.json').read_text())
        assert web['hash']==(ROOT/'logs'/f'{tag}.lock').read_text().strip()
        for entry in web['replays']:
            k=(entry['scene'],entry['teacher']);q=entry['control'];r=old[k]
            assert (q['view'],q['x'],q['y'])==tuple(int(r[s]) for s in ('src','x','y'))
            rows.append(dict(revision=tag,scene=k[0],teacher=k[1],view=q['view'],x=q['x'],y=q['y'],picked=q['seed'],
                     same_pick=int(q['seed']==int(r['picked'])),same_ordered_ids=int(q['sha']==r['sha256']),
                     web_sha=q['sha'],ref_sha=r['sha256'],file=path.name))
    assert len(rows)==96 and all(r['same_pick']and r['same_ordered_ids']for r in rows)
    return rows
if __name__=='__main__':
    rows=controls()
    (OUT/'fresh14_controls.csv').write_bytes(table(rows));print('Matched historical controls',len(rows))
