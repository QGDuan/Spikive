"""Recover accepted iterations from the actual W14 routines, isolated output."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import sys,os,time,json,hashlib,inspect,scipy
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
C=Path(__file__).resolve().parents[1];O=C.parent
D=Path(os.environ.get('SPIKIVE_DATA',(_sp_data)))
J=D/'spikive-w14-budget'
W=O/'gsn-v14'
sys.path.insert(0,str(W/'code'))
import time12 as t,fit_terminal14 as end
def read(p):return json.loads(p.read_bytes())
def write(p,d):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n')
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def raw(s):return D/'spikive-0/training'/s
def keys():return sorted(read(C/'input/plan.json'))
solve=t.minimize
def recover(s):
    k=D/('gsn-v35/fit' if s.startswith('d_') else 'gsn-v34/full14')
    ref=k if s.startswith('d_') else W
    base=read(raw(s)/'base.json')
    clock=read(ref/f'models/time12/{s}_sam2.json');terminal=read(ref/f'models/end14/{s}_sam2.json')
    assert clock['w']==base['weights'] and terminal['sphere']==base['read14']
    out=C/'work'/s
    for lib in (t,end):
        lib.PLY=ref/'ply'
        lib.ADJ=k/'eval'
        lib.DEST=out/'time'
    end.target=out/'end';end.target.mkdir(parents=True,exist_ok=True)
    calls=[];inputs={}
    def minimize(*args,**kw):
        fit=solve(*args,**kw)
        calls.append(dict(accepted=int(fit.nit),evaluations=int(fit.nfev),success=bool(fit.success),message=str(fit.message),options=kw.get('options'),initial=list(args[1]),x=fit.x.tolist()))
        return fit
    def capture(frame,event,value):
        if event=='return' and frame.f_code==t.trials.__code__:
            a=frame.f_locals
            X,M,y,k,q=value
            inputs.update(X=X,M=M,y=y,k=k,q=q)
            for key in ['a','b','strength','sim','lag','live','j']:
                inputs[key]=a[key][a['good']]
    t.minimize=minimize;end.minimize=minimize
    sys.setprofile(capture)
    try:t.run((s,'sam2',clock['receivers'],True))
    finally:sys.setprofile(None)
    end.train14((s,'sam2'))
    a=read(t.DEST/f'{s}_sam2.json');b=read(end.target/f'{s}_sam2.json')
    for field in ['q_train_sha','q_hold_sha','held_task_sha','adj_sha','xyz_sha','feature_sha','train','valid']:assert a[field]==clock[field],(s,field,a[field],clock[field])
    assert b['train']==terminal['train'] and b['test']==terminal['test']
    assert len(calls)==6
    dw=float(np.max(np.abs(np.subtract(a['w'],base['weights']))))
    de=float(np.max(np.abs(np.subtract(b['sphere'],base['read14']))))
    path=J/'tasks'/f'{s}.npz';path.parent.mkdir(exist_ok=True,parents=True)
    np.savez(path,**inputs)
    res=dict(scene=s,n=a['n'],samples=clock['receivers'],train=a['train'],valid=a['valid'],trainSha=a['q_train_sha'],heldSha=a['q_hold_sha'],taskSha=a['held_task_sha'],file=h(path),input=clock['feature_sha'],adj=clock['adj_sha'],clockError=dw,terminalError=de,
             code=[h(Path(lib.__file__)) for lib in [t,end]],scipy=scipy.__version__,calls=dict(zip(['receiver','sphere','sphere_single','signal','signal_single','body'],calls)))
    write(C/f'refs/{s}.json',res)
    print('REF',s,dw,de,[c['accepted'] for c in calls],flush=True)
    return s
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        todo=sys.argv[1:] or keys()
        results=list(pool.map(recover,todo))
    print('DONE',len(results))
