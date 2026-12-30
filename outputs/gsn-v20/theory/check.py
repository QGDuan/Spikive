"""Offline checks: fit vs closed-form arithmetic vs actual JavaScript event gate."""
from pathlib import Path
from event_audit import ROOT,S,np,aggregate,read,json
import subprocess
events={}
for p in sorted((ROOT/'evidence').glob('*.npz')):
    b=read(S/f'models/{p.stem}.json')['params']['wbCheck']
    with np.load(p)as f:
        x=f['x'].astype(float);a=f['addr'].astype(int)
        r=aggregate(x,x[:,6],a,b,np.r_[b['w']],x[:,19],x[:,13:19])
        assert np.max(abs(r['voltage']-f['voltage']))<1.e-11
        assert (r['fire']==f['fire']).all() and (r['stop']==f['hard']).all()
        events[p.stem]=list(zip(x.tolist(),a.tolist(),f['fire'].tolist(),f['hard'].tolist()))
assert len(events)==32
print(subprocess.check_output(['node',str(ROOT/'replay.cjs')],input=json.dumps(events).encode()).decode().strip())

