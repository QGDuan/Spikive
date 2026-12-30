"""Offline data-integrity check, independent of measurements and prompts."""
from fields import *
def audit(kind):
    paths=sorted((cache/'learn'/kind).glob('*.json'))
    assert len(paths)==len(scenes)*len(teachers)
    expected={f'{sc}_{t}'for t in teachers for sc in scenes}
    assert {p.stem for p in paths}==expected
    hashes={}
    for path in paths:
        sc,t=path.stem.split('_')
        info=json.loads(path.read_text())
        meta=json.loads((base/f'ply/{sc}/{t}.json').read_text())
        idx=np.fromfile(path.with_suffix('.idx'),'<u2')
        w=np.fromfile(path.with_suffix('.aff'),'u1').reshape(K,K)
        assert (sc,t,meta['feature_sha'],meta['geometry_sha'],meta['n'])==(info['scene'],info['teacher'],info['feature'],info['geometry'],info['n'])
        assert sh(idx)==info['idx'] and idx.max()<K and len(idx)==meta['n']
        assert sh(w)==info['W'] and np.all(w.diagonal()[1:]==255) and not w[0,:].any() and not w[:,0].any()
        with zipfile.ZipFile(base/'models/linked12.zip') as v:
            ref=json.loads(v.read(f'linked/{sc}_{t}.json'))
            assert (info['reference'],info['idx'])==(ref['W'],ref['idx'])
        hashes[path.stem]=(info['feature'],info['idx'],info['W'])
    print(kind,len(hashes),hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest())
if __name__=='__main__':
    for kind in sys.argv[1:]:audit(kind)
