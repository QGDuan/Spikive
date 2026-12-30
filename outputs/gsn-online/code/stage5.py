"""Prepare the end-of-training RBF synapses and a matched post-fit V4 control.
No switch or click target used here. Keep each CUDA context in its own process.
"""
from pathlib import Path
import os,sys,json,time,subprocess,shutil
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent
TMP=Path(os.environ['GSN5_TMP'])
SCENES='horse garden room scan97 truck lounge bonsai scan24'.split()
def pref(arm):return '' if arm=='v5' else arm+'_'
def root(arm,sc):
    return TMP/arm/sc
def path_for(arm,sc):
    base=root(arm,sc)
    return base/'samples'/str(json.loads((base/'training.json').read_text())['checkpoints'][0])
def post(arm,sc):
    return OUT/f'models/post_{pref(arm)}{sc}.bin'
def net(arm,sc):
    return path_for(arm,sc)/'net'
def cfg(arm,sc):
    folder=root(arm,sc)
    project=Path(json.loads((folder/'config.json').read_text())['project'])
    sys.path[:0]=[str(project),str(project/'libs')]
    return folder
def ready(name,arm,sc):
    if name=='train':return (root(arm,sc)/'success.json').is_file()
    if not ready('train',arm,sc):return False
    if name=='contacts':return (path_for(arm,sc)/'DONE').is_file() and (OUT/f'models/graph_{arm}_{sc}.json').exists()
    if name=='graph':return post(arm,sc).with_suffix('.json').is_file()
    if name=='eval':return (OUT/f'metrics/eval_{arm}_{sc}.csv').is_file()
    if name=='perf':return (OUT/f'metrics/perf_{arm}_{sc}.csv').is_file()
    raise KeyError(name)
def run(name,arm,sc):
    folder=cfg(arm,sc)
    path=path_for(arm,sc)
    if name=='contacts':
        import hashlib
        path_model=OUT/'models'/f'{pref(arm)}{sc}.bin'
        meta=json.loads((folder/'success.json').read_text())
        if hashlib.sha256(path_model.read_bytes()).hexdigest()!=meta['online']['sha256']:
            raise ValueError('online training weights mismatch')
        import contacts_extended as C
        from dtu_scene import config
        import torch
        C.OUT=OUT
        torch.set_num_threads(1)
        C.sample(arm,sc,folder,config(folder/'config.json'),int(path.name),0)
        C.update_table(folder,arm,sc)
        stats=json.loads((folder/'success.json').read_text())
        ref=json.loads((C.RUN/f'adaptive/guided/{sc}/success.json').read_text())
        if arm=='clean':
            assert stats['init_sha256']==json.loads((OUT/f'prepared/{sc}/manifest.json').read_text())['sha256']
        else:assert stats['init_sha256']==ref['init_sha256']
        if arm in ('v5','paired'):assert stats['view_digest']==ref['view_digest']
        elif arm in ('retain','relief'):
            control='uniform' if sc in ('room','scan97','scan24') else 'v5'
            baseline=json.loads((OUT/f'models/training_{control}_{sc}.json').read_text())
            for key in ('init_sha256','view_digest','checkpoints','start','freeze_growth_at'):assert stats[key]==baseline[key]
            if arm=='retain':assert not stats['size_pruning']
            if arm=='relief':assert stats['support']['conditional'] and not stats['support']['geometry']
        elif arm!='key':
            base=root('key',sc)/'success.json'
            if base.exists():assert stats['view_digest']==json.loads(base.read_text())['view_digest']
        assert stats['online']['exact_inheritance'] and stats['online']['views']==json.loads((path/'meta.json').read_text())['token_views']
        for src,to in [(folder/'success.json','training'),(path/'DONE','graph')]:
            shutil.copyfile(src,OUT/f'models/{to}_{arm}_{sc}.json')
    elif name=='graph':
        import torch
        from long_probe import circuit,setup_device
        from temporal import fit
        if not (path/'net/ready').exists():
            device=setup_device()
            with torch.no_grad():args=circuit(sc,path)
            assert (path/'net/ready').is_file()
        fit(sc,net=path/'net',dest=post(arm,sc))
    elif name=='eval':
        from eval5 import evaluate
        evaluate(arm,sc)
    elif name=='perf':
        from perf5 import measure
        measure(arm,sc)
def queue(task,arms):
    prior=dict(contacts='train',graph='contacts',eval='graph',perf='eval')[task]
    jobs=[(a,s) for s in SCENES for a in arms if a in ('v5','paired') or s in ('horse','garden')]
    err=set()
    while True:
        todo=[(a,s) for a,s in jobs if (a,s) not in err and not ready(task,a,s)]
        if not todo:break
        possible=[(a,s) for a,s in todo if ready(prior,a,s)]
        if not possible:
            time.sleep(3);continue
        arm,sc=possible[0]
        t=time.time();print('begin',task,arm,sc,flush=True)
        with (OUT/f'logs/{task}-{arm}-{sc}.log').open('w') as f:
            proc=subprocess.run([sys.executable,'-u',str(__file__),task,arm,sc],stdout=f,stderr=subprocess.STDOUT)
        if proc.returncode or not ready(task,arm,sc):
            print('FAILED',arm,sc,flush=True);err.add((arm,sc))
        else:print('ok',arm,sc,time.time()-t,flush=True)
    if err:raise RuntimeError(err)
if __name__=='__main__':
    if sys.argv[1]=='queue':queue(sys.argv[2],sys.argv[3:] or ['v5','paired'])
    else:run(*sys.argv[1:])
