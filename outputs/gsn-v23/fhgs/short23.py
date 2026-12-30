"""Short endpoints. Pack each completed split and validate before releasing transient PLYs."""
from train23 import *
from archive23 import pack,load
from inputs23 import check
import os
def collect(s,t,arm):
    p=R/f'fields/{arm}/{s}/{t}.ply'
    f=J/f'models/{arm}/{job(s,t)}.json'
    if p.exists():
        pack(s,t,arm)
        verify=json.loads(f.read_text())['export']
        assert json.loads(p.with_suffix('.json').read_text())==verify
        for ext in ('.u16.npy','.parent.npy','.json','.ply'):
            q=p.with_suffix(ext)
            assert q.resolve()==q and q.stat().st_nlink==1
            q.unlink()
    else:
        assert f.exists()
        load(s,t,arm)
if __name__=='__main__':
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(2980*MIB/torch.cuda.get_device_properties(0).total_memory)
    print('grids',check(True),flush=True)
    for s in SCENES:
        for t in FIELDS:
            if (s,t) not in [('scan97','sam1'),('horse','sam1')] and not (J/'metrics'/(job(s,t)+'.json')).exists():
                run(s,t,15,J/'metrics')
            collect(s,t,'FrozenShort')
            gc.collect();torch.cuda.empty_cache()
    print('SHORT COMPLETE',flush=True)
