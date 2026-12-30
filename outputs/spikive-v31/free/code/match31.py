"""Refit nested ablations on the *same* first-pass pulse events as the selected deployment model."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from train31 import *
import os,sys
reads=set()
def audit(event,args):
    if event!='open':return
    f,_,flags=args
    if not isinstance(f,str)or flags&(os.O_WRONLY|os.O_RDWR):return
    if not (f.startswith(str(U.parents[1])) or f.startswith((_sp_data + '/'))):return
    if Path(f).suffix not in ('.npy','.npz','.json','.csv','.ply','.pt','.bin','.pkl'):return
    if any(z in f for z in ('/judge/','/seeds.json','/references/','/metrics/extraFit/','/metrics/bankfit/','/predictions/','/locked/','/masked/','/spikive-v30/free/data/')):
        raise RuntimeError(f)
    reads.add(f)
sys.addaudithook(audit)

def matched(s):
    start=time.perf_counter()
    with t.no_grad():
        e=scene(s);R=statistics(e)
        a=Context(e,R,A);b=Context(e,R,H)
        r,trace=acquire(e,None,'Spectrum',(a,b),cpu(e.g),0,32,320)
    models={}
    for mode in ('Compress','NoLaunch','NoScale','NoGain'):
        f=fit(r,mode);f.update(policy='Spectrum')
        models['OnePass'if mode=='Compress'else mode]=f
    old=read(U/f'work/final/{s}.json')
    assert trace==old['trace'][0] and e.lock==old['source']
    assert old['models']['OnePass']==models['OnePass']
    assert not e.token.requires_grad and sha(cpu(e.token))==e.lock['token']
    models['Compress']=old['models']['Compress']
    result=dict(scene=s,source=e.lock,models=models,default='OnePass',trace=old['trace'],
                paired=True,first_model_exact=True,seconds=time.perf_counter()-start,MiB=t.cuda.max_memory_reserved()//2**20)
    save(U/f'work/paired/{s}.json',result)
    print(s,np.round(list(models['OnePass']['parameters'].values()),3),trace['rows'],trace['mismatch'],round(result['seconds'],3),result['MiB'],flush=True)
if __name__=='__main__':
    setup()
    for s in (sys.argv[1:]or all_scenes):
        if (U/f'work/paired/{s}.json').exists():continue
        matched(s);t.cuda.empty_cache()
    save(U/'qa/model-inputs.json',sorted(reads))

