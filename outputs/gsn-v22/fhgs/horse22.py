"""Isolate the secondary horse stress-test archives, optics and controls."""
import argparse,os,sys,json,gc
from pathlib import Path
import numpy as np
from unittest.mock import patch
J=Path(__file__).resolve().parent
H=J/'horse'
R=Path(os.environ['R'])
S,T='horse','sam1'
MODES=('BoundShort','Bound15','Bound30')

def prepare_gpu():
    # Import native FHGS prior to historical PLY helpers that change sys.path.
    from fit20 import torch,setup,MIB
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(2550*MIB/torch.cuda.get_device_properties(0).total_memory)
    return driver

def process(action,arm,dest):
    (R/"horse/tmp").mkdir(parents=True,exist_ok=True)
    if action in ('measure','decompose','examples'):
        driver=prepare_gpu()
        import measure22
        import decompose22
    import archive22 as arc
    from data15 import dump,sha
    from structure22 import inspect
    old_paths=arc.paths
    def path(s,t,mode):
        return H/old_paths(s,t,mode).relative_to(J)
    with patch.object(arc,'R',R/'horse'),patch.object(arc,'paths',path):
        if action=='pack':
            arc.pack(S,T,arm)
        elif action=='cold':
            arc.restore_one(S,T,arm,dest,cold=True)
        elif action=='measure':
            with patch.object(measure22,'E',H/'measure'):
                measure22.run(arm,S,T)
            if arm!='D19':
                base=arc.original(S,T)
                _,y,ix,_,info=arc.load(S,T,arm,base)
                report=inspect(base[1],y,ix)
                dump(H/'measure'/arm/'structure.csv',[dict(scene=S,teacher=T,arm=arm,field=info['ply_sha'],**report)])
        elif action=='decompose':
            assert arm=='Bound30'
            with patch.object(decompose22,'E',H/'measure'),patch.object(decompose22,'CASE',(S,T)):
                decompose22.analyze(arm)
        elif action=='examples':
            from fit20 import load_views,torch
            from variation22 import exact
            base=arc.original(S,T)
            d=load_views(S,True)
            a,_,_=measure22.restore('D19',S,T,base)
            for phase in ('D19','Bound15','Bound30'):
                b,ix,_=measure22.restore(phase,S,T,base)
                uid=torch.tensor(ix,device='cuda').int()
                v=d.held[0]
                _,tv=exact(a,b,d,v,uid)
                measure22.snapshot(b,d,v,R/'horse'/(phase+'.npz'),tv)
        else: raise ValueError(action)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('pack','cold','measure','decompose','examples'))
    parser.add_argument('arm',choices=('D19',*MODES))
    parser.add_argument('--dest',type=Path)
    a=parser.parse_args()
    process(a.action,a.arm,a.dest)
