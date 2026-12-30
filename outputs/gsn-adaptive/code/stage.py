"""One process per stage. All paths are relative to the research workspace."""
import sys,time,subprocess,os,json
from pathlib import Path
from train_extended import W,STEPS,OUT,RUN
ROOT=Path(__file__).parent
REUSE={'room':'fixed','scan97':'fixed','truck':'repeat'}
def workdir(sc,arm):
    if arm=='control' and sc in REUSE:
        return RUN/f'rbf/long/{REUSE[sc]}/{sc}'
    return W/arm/sc
def source(sc,arm):
    return workdir(sc,arm)/'samples'/str(STEPS[sc])
def stage(name,arm,sc):
    root=workdir(sc,arm)
    path=source(sc,arm)
    if name=='contacts':
        if (path/'DONE').exists():return
        if not (root/'success.json').exists():raise FileNotFoundError(root)
        subprocess.run([sys.executable,'-u',str(ROOT/'contacts_extended.py'),arm,sc,str(STEPS[sc])],check=True)
    elif name=='graph':
        if (path/'net/ready').exists():return
        assert (path/'DONE').is_file()
        from long_probe import circuit,setup_device
        import torch
        device=setup_device()
        with torch.no_grad():args=circuit(sc,path)
        assert (path/'net/ready').is_file()
    elif name=='time':
        from temporal import fit
        target=OUT/'models'/f'{sc}_{arm}_temporal.bin'
        if not target.exists():fit(sc,net=path/'net',dest=target)
        if arm=='guided':
            alias=path/'net/models'/f'{sc}_temporal.bin'
            if not alias.exists():alias.symlink_to(target)
        print('temporal',target)
    elif name=='eval':
        from eval_extended import evaluate
        evaluate(sc,arm)
    elif name=='web':
        subprocess.run([sys.executable,'-u',str(ROOT/'webadapt_pack.py'),'pack',sc],check=True)
if __name__=='__main__':
    t=time.time();stage(*sys.argv[1:]);print('complete',sys.argv[1:],time.time()-t,flush=True)
