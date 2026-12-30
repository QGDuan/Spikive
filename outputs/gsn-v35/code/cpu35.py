"""Run original W14 feature partitions, physical graph, membrane and readout in parallel on the full point arrays."""
from common35 import *
from concurrent.futures import ProcessPoolExecutor
import time,traceback
import spatial12 as sp,groups12 as group
import self12_train as train,self12_geom as geom,self12_pool as pool
sp.Z=group.Z=K
sp.plan=group.plan=plan
sp.workspace=group.workspace=lambda s:K/'rgb'/s
train.root=geom.root=pool.root=K/'gsn-v12'
sys.path.insert(0,str(W/'code'))
import time12 as tm,fit_terminal14 as term
for module in [tm,term]:
    module.PLY=K/'ply';module.ADJ=K/'eval';module.DEST=K/'models/time12'
term.target=K/'models/end14'
def step(item):
    s,kind=item
    done=K/'stages'/f'{s}-{kind}.json'
    if done.is_file():return True
    deadline=time.time()+900
    while not (K/f'ply/{s}/sam2.json').exists():
        if time.time()>deadline:raise TimeoutError(s)
        time.sleep(.5)
    start=time.monotonic()
    try:
        if kind=='heat':
            geom.project(s)
            train.train((s,'sam2',{'A':train.variants['A']}))
            pool.pool((s,'sam2','A',64))
        if kind=='spatial':
            sp.work((s,['sam2']))
            for v in ('spatial','native'):group.run((s,'sam2',v))
        if kind=='time':
            meta=js(K/'ply'/s/'sam2.json')
            tm.run((s,'sam2',min(65536,js(M/f'lift/{s}.json')['valid']),True))
            term.train14((s,'sam2'))
        save(done,dict(scene=s,stage=kind,seconds=time.monotonic()-start))
        print('PASS',s,kind,round(time.monotonic()-start,2),flush=True)
        return True
    except Exception:
        print('ERROR',s,kind,traceback.format_exc(),flush=True);return False
if __name__=='__main__':
    jobs=[(s,k)for s in (sys.argv[1:]or scenes)for k in ('heat','spatial','time')]
    with ProcessPoolExecutor(6)as ex:out=list(ex.map(step,jobs))
    assert all(out)
