"""Restore the three V21 turntable inputs for ../eval/native.py."""
from pathlib import Path
import argparse,shutil,tempfile
import native_archive as case
from cold21 import restore

def stage(out):
    targets={'Protected15':'native/k15000','Protected30':'native/ply','Projected30':'projection'}
    meta=out/'native'/(case.TAG+'.json')
    for sub in targets.values():
        if any((out/sub/case.S).glob(case.T+'.*')):
            raise FileExistsError(out/sub)
    if meta.exists():
        raise FileExistsError(meta)
    with tempfile.TemporaryDirectory() as td:
        old=case.U16
        try:
            case.U16=Path(td)/'base'
            restore(case.S,case.T,case.U16)
            for arm,sub in targets.items():
                record=case.export(arm,out/sub)
                print(arm,record['ply_sha'],flush=True)
            shutil.copyfile(case.NEW/(case.TAG+'.json'),meta)
        finally:
            case.U16=old

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dest',type=Path,default=case.R)
    stage(p.parse_args().dest)
