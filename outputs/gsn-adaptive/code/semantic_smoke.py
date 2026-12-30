"""Small direct hook check. Uses a temporary directory and no evaluation masks."""
from pathlib import Path
import tempfile,sys,time,csv,json
import numpy as np
import torch
from more_train import make_trainer
from dtu_scene import config
from semantic_density import install
BASE=Path(__file__).resolve().parents[3]
RUN=BASE/'work/interactive'
OUT=BASE/'outputs/gsn-adaptive'

def rows(f):
    a=np.ascontiguousarray(f.detach().cpu().numpy())
    return {r.tobytes() for r in a}

def check(tr):
    g=tr.gaussians
    initial=rows(g.get_semantic)
    n0=g.num_points
    wrap=install(tr,OUT/'metrics/semantic_smoke.csv')
    try:
        start=time.perf_counter()
        tr.run()
        result=wrap.summary()
        final=rows(g.get_semantic)
        result.update(first=n0,last=g.num_points,first_unique=len(initial),last_unique=len(final),
                      new_features=len(final-initial),seconds=time.perf_counter()-start)
        assert not final-initial and not g.get_semantic.requires_grad
        assert all(r['selected']<=r['budget'] for r in wrap.rows)
        assert result['events']>0 and result['promoted']>0
        (OUT/'metrics/semantic_smoke.json').write_text(json.dumps(result,indent=2))
        print(result)
    finally:tr.cleanup()

if __name__=='__main__':
    c=config(RUN/'scenes/room/config.json')
    c['project']=RUN/'corrected'
    with tempfile.TemporaryDirectory() as tmp:
        tr=make_trainer(c,Path(tmp),800,prepared=True)
        tr.save_iterations=[];tr.test_iterations=[]
        check(tr)
