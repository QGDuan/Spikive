import json
from pathlib import Path
U=Path(__file__).resolve().parents[1]
Z=U.parent
def read(p):return json.loads((Z/p).read_bytes())
a=read('extended/metrics/maps.json');b=read('frontier/objects/unused.json');c=read('frontier/objects/reserved.json')
assert set(a)==set(b)==set(c)
split={}
for s,v in a.items():
    train,held=set(v['train']),set(v['held'])
    new=set(map(int,b[s]));extra=set(c[s])
    assert not (train & held or new & (train|held)) and extra<=new
    t=sorted(train|(new-extra))
    split[s]=dict(train=t,held=sorted(held),unused=sorted(extra),original=sorted(train))
    print(s,len(train),len(t),len(extra),b[s][next(iter(b[s]))]['native'] if new else None)
(U/'metrics').mkdir(exist_ok=True)
(U/'metrics/train.json').write_text(json.dumps(split,indent=1)+'\n')
