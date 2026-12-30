"""Test independent click against sealed bitsets, including plain V33 paths."""
from click import Online,setup,np,json,read,M,t
import gc
def test():
 setup()
 req=read(M/'qa/query.json')
 scene=req['scene'];seed=req['groups']['lid']['points'][0][0]
 path=M/f'chpred/main/{scene}'
 baseline=read(M/f'predictions/main/{scene}.json')
 ref=read(path.with_suffix('.json'))
 tasks={}
 for r in (baseline,ref):
    for e in r['events']:
        if e['seed']==seed and (r is ref or e['method'] in ('V33Top','V33D','V33M')):
            tasks[e['method']]=e
 for method,ev in tasks.items():
    f=Online(scene,method)
    p=f.query3d([[seed,1]])
    assert p['sha']==ev['sha'] and p['hierarchy']['selected']==ev['hierarchy']['selected']
    path=M/f'{"chpred"if "C" in method else "predictions"}/main/{scene}.npz'
    with np.load(path) as z:
        assert np.array_equal(np.sort(p['ids']),np.nonzero(np.unpackbits(z[method][ev['q']]))[0])
    print(method,len(p['ids']),p['hierarchy']['selected'],p['sha'],flush=True)
    if method==req['mode']:
        q=req['groups']['adjust'];v=f.query3d(q['points'],q['level'])
        assert len(v['prompts_hierarchy'])==3 and v['hierarchy']['selected']=='middle'
        assert v['synapse']['order']==3 and all((i in v['ids'])==bool(l)for i,l in q['points'])
        print('multi',len(v['ids']),v['sha'],flush=True)
        for bad in ([],[[seed,0]],[[seed,1],[seed,0]],[[f.n,1]]):
            try:f.query3d(bad)
            except ValueError:continue
            raise AssertionError('invalid query accepted')
    del f;gc.collect();t.cuda.empty_cache()
 assert len(tasks)==15
if __name__=='__main__':test()
