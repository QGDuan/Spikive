"""Rebuild same-model U16 from its read-only archive, one field at a time."""
from pathlib import Path
import argparse,sys,tempfile,gc
import numpy as np
import export21 as branch
import native_archive as case
from export21 import J,SCENES,FIELDS,ARMS,digest
from data15 import save,sha
sys.path.insert(0,str(J.parents[1]/'gsn-v16/code'))
from archive16 import restore
sys.path.pop(0)
NATIVE=('Native30',*case.SOURCES)

def run(s,t,selected,dest):
    assert s in SCENES and t in FIELDS and (not set(selected)&set(NATIVE) or (s,t)==(case.S,case.T))
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        original,other=branch.U16,case.U16
        try:
            branch.U16=case.U16=root/'u16'
            restore(s,t,branch.U16)
            if 'D19' in selected:
                h,x,r=branch.original(s,t)
                ix=np.arange(len(x),dtype='<i4')
                here=(dest or root)/'D19'
                if any((here/s).glob(t+'.*')):
                    raise FileExistsError(here/s/t)
                info=save(here,s,t,h,x,r,dict(arm='D19',u16_index=sha(ix)))
                np.save(here/s/(t+'.u16.npy'),ix)
                assert info['ply_sha']==digest(h,x)
                del x
                print(s,t,'D19',info['ply_sha'],flush=True)
            if set(selected)&set(ARMS):
                out=branch.export(s,t,dest or root)
                for name,item in out.items():
                    print(s,t,name,item['ply_sha'],flush=True)
            for name in NATIVE:
                if name in selected:
                    d=(dest or root)/name
                    r=case.export(name,d)
                    print(s,t,name,r['ply_sha'],flush=True)
        finally:
            branch.U16,case.U16=original,other
    gc.collect()

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('branches','native',*NATIVE))
    cli.add_argument('--scene',choices=SCENES)
    cli.add_argument('--teacher',choices=FIELDS)
    cli.add_argument('--dest',type=Path)
    args=cli.parse_args()
    if args.mode=='branches':
        if args.dest and (not args.scene or not args.teacher):
            cli.error('single scene and teacher required for a persistent destination')
        for s in SCENES:
            for t in FIELDS:
                if args.scene in (s,None) and args.teacher in (t,None):
                    run(s,t,('D19',*ARMS),args.dest)
    else:
        if args.scene not in (case.S,None) or args.teacher not in (case.T,None):
            cli.error('the native ablation was only run on scan97 sam1')
        run(case.S,case.T,NATIVE if args.mode=='native' else (args.mode,),args.dest)
