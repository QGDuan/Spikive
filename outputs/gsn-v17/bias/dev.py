"""Development on old pixels. Match V16 ordered ID and timing receipts."""
from pathlib import Path
import tempfile, subprocess, argparse, inspect, os, json, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import run16 as base
from run16 import SCENES, FIELDS, sha, meta
T=Path(os.environ['RAM17'])
B=Path(os.environ['B17'])
DIR=Path(__file__).resolve().parent
base.LIVE=T/'ply';base.E=T/'eval'
call=inspect.getsource(base.execute)
assert call.count("Z/'code/field16.cjs'")==1
exec(call.replace("Z/'code/field16.cjs'","DIR/'run.cjs'"))
def run(s,t,tags):
    tic=time.monotonic()
    tag=f'{s}_{t}'
    assert (T/f'root/stage/{tag}.json').is_file()
    src=base.E/'dev/in'/f'{tag}_U16.json'
    queries=json.loads(src.read_bytes())
    with tempfile.TemporaryDirectory(dir=B/'tmp')as d:
        out=Path(d)
        rec=base.build(s,t,'U16',{k:'groupspread'for k in tags},out,None)
        assert queries['ply_sha']==rec['ply'] and queries['n']==rec['total']
        rec['deltas']={}
        for label in tags:
            if label in ('B00','BN'):continue
            p=B/label/tag
            for _ in range(240):
                if p.with_suffix(".json").is_file():break
                time.sleep(.25)
            proof=meta(p)
            assert (s,t)==(proof['scene'],proof['teacher'])
            assert proof['source']['W']==rec['packs']['groupspread']['gain']
            assert proof['source']['idx']==rec['packs']['groupspread']['codes']
            assert proof['source']['src'][0]['feature']==rec['feature']
            assert proof['model']==sha(p.with_suffix('.npz').read_bytes())
            with np.load(p.with_suffix('.npz'))as m:
                b=m['bias17']
                assert b.dtype==np.int8 and b.shape==(2048,2048) and sha(b)==proof['delta']
                b.tofile(out/(label+'.i8'))
            rec['deltas'][label]=proof['delta']
        result=execute(out,rec,queries['rows'],[])
        if {'B00','BN'}<=result.keys():
            for key in result['B00'][0]:
                if not key.endswith('ms'):assert np.array_equal(result['B00'][0][key],result['BN'][0][key]),key
        for label,(arr,summary)in result.items():
            dst=base.E/'dev/out'/f'{tag}_{label}.npz'
            dst.parent.mkdir(exist_ok=True,parents=True)
            with dst.with_suffix('.part').open('wb')as f:np.savez(f,**arr)
            dst.with_suffix('.part').replace(dst)
            proof=dict(sha=sha(dst.read_bytes()),ids_sha=sha(arr['ids']),input=sha(src.read_bytes()),model=rec,trace=summary)
            path=B/'dev'/f'{tag}_{label}.json'
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(json.dumps(proof))
    print(tag,round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tags',nargs='+');ap.add_argument('-j',type=int,default=4)
    ap.add_argument('--scenes',nargs='+',choices=SCENES,default=SCENES)
    ap.add_argument('--teachers',nargs='+',choices=FIELDS,default=FIELDS)
    a=ap.parse_args()
    assert all(v.isalnum() and v.startswith('B') for v in a.tags)
    with ThreadPoolExecutor(a.j)as pool:
        list(pool.map(lambda st:run(*st,a.tags),[(s,t)for s in a.scenes for t in a.teachers]))
