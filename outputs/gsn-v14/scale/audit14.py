"""Check independent training traces against the matching model-local inputs."""
from fields import *
import csv
root14=Path(__file__).parent
out=[]
for d in sorted((cache/'learn').glob('s*')):
 tags={}
 for t in teachers:
    for sc in scenes:
        q=d/f'{sc}_{t}'
        h=json.loads(q.with_suffix('.json').read_text())
        m=json.loads((base/f'ply/{sc}/{t}.json').read_text())
        r=json.loads((root14.parent.parent/f'gsn-v13/models/scale13/{sc}_{t}.json').read_text())
        assert (h['scene'],h['teacher'],h['n'],h['feature'],h['geometry'])==(sc,t,m['n'],m['feature_sha'],m['geometry_sha'])
        assert (h['reference'],h['operator'],h['old'])==(r['reference'],r['operator'],r['original'])
        w=np.fromfile(q.with_suffix('.aff'),'u1').reshape(K,K)
        c=np.fromfile(q.with_suffix('.idx'),'<u2')
        assert sh(w)==h['W'] and sh(c)==r['idx']==h['idx'] and c.max()<K
        assert len(c)==h['n'] and not w[0].any()and not w[:,0].any()and (w.diagonal()[1:]==255).all()
        out.append(dict(name=d.name,scene=sc,teacher=t,digest=h['W'],feature=h['feature'],idx=h['idx'],old=h['old'],operator=h['operator'],**h.get('logistic',{})))
        tags[sc,t]=h
 for k in ('W','feature','idx','old'):assert len({v[k]for v in tags.values()})==32
with (root14/'fit14.csv').open('w',encoding='utf-8-sig')as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)))
    w.writeheader();w.writerows(out)
print('Verified',len(out),'independent matrix hashes')
