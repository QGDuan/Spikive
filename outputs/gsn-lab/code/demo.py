"""Query a packaged scene without SAM, GPU, rendering or ground truth.
Uses the original frozen pulse circuit and the same 8-dimensional learned
gate as the Web viewer. Run with the code directories in PYTHONPATH.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from context import Context,DATA
from neural import weights,pick
from native import Fast
from pulse import Network

class GSNReadout:
    def __init__(self,scene,local_file,knn=False):
        manifest=json.loads((DATA/'manifest.json').read_text())
        if scene not in manifest:raise ValueError("Choose a packaged scene.")
        if hashlib.sha256((DATA/(scene+'.bin')).read_bytes()).hexdigest()!=manifest[scene]['sha']:
            raise ValueError('Mismatched or damaged context table')
        self.votes=Context(scene)
        local=Network.load(local_file)
        if len(local.Bn)!=self.votes.n or local.decay!=0:raise ValueError('Wrong circuit')
        self.net=Fast(local)
        models=json.loads((DATA.parent/'metrics/gates.json').read_text())
        self.params=weights(models,'near' if knn else 'pulse',scene)
    def click(self,seed):
        if not isinstance(seed,(int,np.integer)) or not 0<=seed<self.votes.n: raise ValueError('Invalid seed')
        local=self.net.click(seed)[0]
        return pick(local,self.votes.predict(seed),self.params)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scene')
    p.add_argument('seed',type=int)
    p.add_argument('--knn',action='store_true')
    p.add_argument('--ids',type=Path)
    a=p.parse_args()
    file=DATA.parents[2]/'work/interactive/scenes'/a.scene/'extended'/('near_instant_snn.npz' if a.knn else 'ray_instant_snn.npz')
    run=GSNReadout(a.scene,file,a.knn)
    ids,explain=run.click(a.seed)
    if a.ids:np.save(a.ids,ids,allow_pickle=False)
    print(json.dumps(dict(seed=a.seed,n=len(ids),**explain)))
