"""Replay all original and extension markers via the standalone query interface."""
from query import *
t.cuda.set_per_process_memory_fraction(.28)
results={}
for s in SCENES+list(plan):
    net=Neurons(s)
    seeds=read(Q/'judge/nomask/seeds.json'if s in plan else L/'seeds.json')[s]
    ref=L/('extra'if s in plan else 'locked')/(s+'.npz')
    with np.load(ref)as z:rows=z['NoMask']
    assert len(rows)==len(seeds)
    for seed,bits in zip(seeds,rows):
        ids,r=net.click(seed)
        assert r['bits_sha256']==sha(bits)
        assert np.array_equal(ids,np.flatnonzero(np.unpackbits(bits,count=r['n'])))
    results[s]=len(seeds);del net;t.cuda.empty_cache()
    print(s,len(seeds),'OK',flush=True)
assert sum(results.values())==191
save(L/'metrics/query_replay.json',results)
