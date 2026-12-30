"""Verify each disk reconstruction and the complete camera exposure inventory."""
from common import *
from base import folder,GROUP
result={}
for s in SCENES:
    f=folder(s);meta=read(f/'sam2.json')
    assert hd(f/'sam2.ply')==meta['ply_sha'] and meta['frozen'] and meta['teacher']=='sam2'
    c=PLAN[s];train=c['train'];held=c['held']
    assert not set(train)&set(held)
    assert sha(xyz_of(s,'sam2'))==read(D/f'graph/{s}_sam2.json')['xyz']
    assert list(train)==read(D/f'optics/metrics/{s}_sam2.json')['views']
    for v in train:
        m=read(D/f'tokens/sam2/{s}_{v}.json')
        assert m['rgb_sha256']==c['cameras'][str(v)]['rgb_sha'] and m['feature_postprocess']=='none'
    result[s]=dict(group=GROUP[s],train=train,held=held,points=meta['n'],sha={str(p):hd(p)for p in (f/'sam2.ply',f/'sam2.json',f/'camera.json')})
assert sum(len(m['train'])for m in result.values())==296
save(Z/'metrics/maps.json',result)
print('verified',len(result),'maps')

