import json,csv,subprocess,numpy as np,hashlib,tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
N=D.parents[1]
read=lambda f:list(csv.DictReader(f.open(encoding='utf-8-sig')))
inputs={};truth={}
for r in read(N/'eval/query19.csv'):
    inputs.setdefault(r['scene'],[]).append(dict(x=int(r['x']),y=int(r['y']),q=int(r['q']),src=int(r['src']),views=[int(v)for v in r['views'].split('|')]))
for r in read(N/'eval/seed19.csv'):
    truth[r['scene'],r['teacher'],r['geometry'],int(r['q'])]=int(r['seed'])
with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
    f=Path(tmp)/'in.json';f.write_text(json.dumps(inputs))
    o=Path(tmp)/'out.json'
    subprocess.run(['node',D/'rays.cjs',f,o],check=True)
    rows=json.loads(o.read_bytes())
assert len(rows)==2120
for r in rows:
    s,t,g,v=r['scene'],r['teacher'],r['geom'],r['view']
    assert r['seed']==truth[s,t,g,r['q']]
    if r['inside']:
        p=Path(f'/dev/shm/gsn19/eval/maps/{s}_{t}_{g}_{v}.npy')
        assert np.load(p,mmap_mode='r')[r['ty'],r['tx']]==r['peak']
with (D/'tracks.csv').open('w',encoding='utf-8-sig',newline='')as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
for g in ['U14','U16']:
    print(g,{k:sum(r[k]for r in rows if r['geom']==g)for k in ['inside','filtered','matched','strict']})

