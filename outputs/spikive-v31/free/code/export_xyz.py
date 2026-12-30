"""Offline optical indexing. Strided XYZ fields only. Never called by the learner or runtime."""
from pathlib import Path
import numpy as np, json, hashlib
root=Path(__file__).resolve().parents[1]
storage=root/'xyz';storage.mkdir(exist_ok=True)
sig={}
for s in 'horse truck garden bonsai room lounge scan24 scan97'.split():
    home=root.parents[1]/f'gsn-v14/ply/{s}'
    row=json.loads((home/'sam2.json').read_text())
    ply=home/'sam2.ply'
    n=row['n']
    stride,rem=divmod(ply.stat().st_size-row['header'],n)
    assert rem==0 and stride==440
    with ply.open('rb')as handle:
        names=[a.split()[-1]for a in handle.read(row['header']).decode('ascii').splitlines()if a.startswith('property ')]
        assert names[:3]==['x','y','z']
    layout=np.dtype(dict(names=['xyz'],formats=[('<f4',(3,))],offsets=[0],itemsize=stride))
    x=np.memmap(ply,mode='r',offset=row['header'],dtype=layout,shape=(n,))['xyz'].copy()
    assert x.shape==(n,3)
    geom=json.loads((root.parents[1]/f'gsn-v26/raw/graph/{s}_sam2.json').read_text())
    assert hashlib.sha256(x).hexdigest()==geom['xyz']
    np.save(storage/f'{s}.npy',x,allow_pickle=False)
    sig[s]=dict(n=n,shape=list(x.shape),xyz=geom['xyz'],file=str(ply),offsets=[0,4,8],stride=stride)
(storage/'source.json').write_text(json.dumps(sig,indent=1)+'\n')
