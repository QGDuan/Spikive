"""Verify a direct deployment-decoder replay against archived predictions, without CUDA or GT."""
from pathlib import Path
import numpy as np
import csv,hashlib,os,json
root=Path(__file__).resolve().parents[1]
met=root/'metrics'
tmp=Path(os.environ['P11_TMP'])
def sha(a):return hashlib.sha256(a).hexdigest()
def verify():
    with (met/'p11_release.csv').open(encoding='utf-8-sig')as f:
        cases=[r for r in csv.DictReader(f) if r['tag'] in ('U0symmetric','W11symmetric')]
    assert len(cases)==64
    total=0
    for stored in cases:
        sc=stored['sc']; t=stored['teacher']; tag=stored['tag']; k=f'{sc}_{t}_{tag}'
        path=tmp/'raw'/k
        h=json.loads(path.with_suffix('.json').read_text())
        for key in ('fieldPly','sha','adjSha','graph','result','edges','addedEdges','direction','threshold','low'):
            assert stored[key]==str(h['proof'][key]), (k,key)
        with np.load(met/'p11_ids'/f'{k}.npz')as z:
            rows=np.asarray(h['rows'])
            assert sha(z['ids'])==sha(path.with_suffix('.bin').read_bytes())==stored['result']
            assert np.array_equal(z['seeds'],rows[:,0])
            assert np.array_equal(np.diff(z['offsets']),rows[:,1])
            assert np.array_equal(z['layers'],rows[:,4])
            assert np.array_equal(z['blocked'],rows[:,5])
            total+=len(rows)
    assert total==3216
    print('Exact archive replay, native + 17-level RVQ:',len(cases),'files,',total,'prompts')
if __name__=='__main__':verify()
