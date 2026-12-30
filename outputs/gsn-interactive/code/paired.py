"""Paired experiment on a prepared reconstruction with exactly the same initial feature PLY."""
from pathlib import Path
import json,sys,hashlib
from regions import PAIRS
from dtu_scene import config,prepare
from more_train import make_trainer
from observations import generate
from evidence import collect
from fit import Evidence,gates
from binary import Graph

def run(base,source,project,version,end=1500):
    target=base/'paired'/version/source.name
    target.mkdir(parents=True,exist_ok=True)
    c=config(source/'config.json')
    if version.endswith("_73"):c["gsn"]["random_seed"]=73
    c.update(project=project, model=str(target/'gs_model'/f'gs_{end}.ply'))
    c['gsn']['examples']=[]
    (target/'config.json').write_text(json.dumps(c,default=str,indent=2))
    if not Path(c['model']).exists():
        tr=make_trainer(c,target,end,prepared=True)
        try:tr.run()
        finally:tr.cleanup()
    sys.path.insert(0,str(project/"libs"))
    import core.renderer
    import non_diff_mechanism
    assert str(project) in non_diff_mechanism._C.__file__, non_diff_mechanism._C.__file__
    meta=json.loads((source/'meta.json').read_text())
    print('active',non_diff_mechanism._C.__file__,flush=True)
    meta.update(initial_sha256=hashlib.sha256((c['workspace']/'points3d_with_features.ply').read_bytes()).hexdigest())
    (target/'meta.json').write_text(json.dumps({k:meta[k] for k in ['initial_sha256','pair','train']},indent=2))
    assert meta['pair']==PAIRS[source.name]
    if not (target/'data/ray.npz').exists():
        prepare(c,target/'contacts')
        generate(target/'obs',c,meta['train'],meta['pair'])
        collect(target/'obs',source/'masks',target/'contacts',target/'data',meta['train'])
    (target/'models').mkdir(exist_ok=True)
    for kind in ['ray','knn']:
        ev=Evidence(target/'data',kind)
        for method,cut in [('votes',.75),('views',.8)]:
            Graph.compile(gates(ev.net,ev.score(method)>=cut)).save(target/'models'/f'{kind}_{method}.npz')
    print('PAIRED OK',source.name,version)
if __name__=='__main__':
    base,key,repo,v=sys.argv[1:]
    run(Path(base).resolve(),Path(base).resolve()/'scenes'/key,Path(repo).resolve(),v)
