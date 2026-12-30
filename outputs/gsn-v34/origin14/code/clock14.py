"""Re-fit membrane and terminal parameters only from the original 3D observations."""
import sys, os, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
K=Path(os.environ['K'])
W=Path(os.environ['W'])
sys.path.insert(0,str(W/'code'))
import time12 as t,fit_terminal14 as e
for module in [t,e]:
    module.PLY=K/'ply'
    module.ADJ=K/'eval'
    module.DEST=K/'models/time12'
e.target=K/'models/end14'
def run(sc):
    meta=json.loads((t.PLY/sc/'sam2.json').read_text())
    t.run((sc,'sam2',min(65536,meta['n']),True))
    e.train14((sc,'sam2'))
    print(sc,'done',flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run,sorted(p.stem for p in (K/'eval/rays').glob('*.npz'))))
