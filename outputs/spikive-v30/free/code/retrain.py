"""Recreate W/B in memory and byte-check model coefficients. Python file read inventory for training only."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import sys,json,os
from pathlib import Path
log=set()
root=Path(__file__).resolve().parents[1]
out=str(root.parents[1])+'/'
def audit(event,args):
    if event!='open':return
    name,mode,flags=args
    if not isinstance(name,str) or flags&(os.O_WRONLY|os.O_RDWR):return
    if not (name.startswith((out,(_sp_data + '/')))):return
    if Path(name).suffix not in ('.npy','.npz','.json','.csv','.ply','.pt','.pth','.bin','.pkl'):return
    log.add(name)
    if any(x in name for x in ('/seeds.json','/judge/','/predictions/','/locked/','/metrics/bankfit/','/metrics/extraFit/','/masked/','/labels/','/references/')):
        raise RuntimeError('Non-training input '+name)
sys.addaudithook(audit)
from learn30 import *
def run(s):
    tic=time.monotonic()
    e=scene(s)
    digest=sha(cpu(e.token))
    assert digest==e.lock['token']
    rows=trials30(e);times=[]
    result={}
    for mode in ('Joint','Tied','NoScale','ScaleOnly'):
        start=time.monotonic()
        result[mode]=fit30(rows,mode)
        times.append(time.monotonic()-start)
    total=time.monotonic()-tic
    assert sha(cpu(e.token))==digest
    assert not e.token.requires_grad
    # The prior model is opened only for a comparison after all independent optimization.
    trainlog=sorted(log)
    prior=read(U/f'data/{s}.json')
    assert e.lock==prior['source']
    comparison={}
    for k,v in result.items():
        old=prior['models'][k]
        delta=max(abs(y-old['parameters'][x])for x,y in v['parameters'].items())
        comparison[k]=dict(parameter_equal=v['parameters']==old['parameters'],complete_equal=v==old,delta=delta)
    print(s,max(a['delta']for a in comparison.values()),round(total,3),flush=True)
    return dict(scene=s,token=digest,compare=comparison,seconds=total,seconds_per_arm=times,
                optimizer_rows=len(rows[0]),peak_MiB=t.cuda.max_memory_reserved()//2**20)
if __name__=='__main__':
    gpu_setup();rows=[]
    for s in all_scenes:
        rows.append(run(s))
        t.cuda.empty_cache()
    save(U/'qa/retrain.json',dict(scenes=rows,reads=sorted(log)))
    assert max(c['delta']for r in rows for c in r['compare'].values())<1.e-6

