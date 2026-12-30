"""Recreate SAM2's frozen W14 input from RGB training cameras. Use historical local fit in a private directory."""
from pathlib import Path
import os,sys,torch,json,hashlib,numpy as np
K=Path(os.environ['K']);O=Path(os.environ['O'])
V=O/'gsn-v9'
os.environ.update(GSN7_TMP='/dev/shm/gsn9/render',GSN7_SCALE='1')
os.environ.pop('RENDER9_ASSESSMENT',None)
import render9_extract as r
r.TMP=K/'input';r.ROOT=K/'input'
(r.ROOT/'metrics').mkdir(exist_ok=True,parents=True)
torch.set_num_threads(1)
if sys.argv[1]=='grid':
    r.extract('sam2')
    sys.exit()
import base8
base8.TMP=Path('/dev/shm/gsn9/general')
import general9_local as g
g.W=K/'input';g.TMP=K/'eval';g.GRID=K/'input'
for s in g.SC:
    with np.load(g.TMP/'rays'/f'{s}.npz') as rays:
        assert list(rays['views'])==g.b.plan[s]['train']
    (g.TMP/'rays'/f'{s}.ready').write_text('ok\n')
    g.extract('sam2',s)
    q=Path('local')/(s+'_sam2.json')
    first=json.loads((g.W/q).read_text())
    old=json.loads((V/'models/general9'/q).read_text())
    assert first==old
    print(s,'V9 input hash verified',first['feature'],flush=True)
