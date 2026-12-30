"""Allow GPU replay when prior sessions' RAM cache is absent. Writes only to this job's scratch."""
from pathlib import Path
import os,sys,argparse,runpy
J=Path(__file__).resolve().parent
BASE=Path(os.environ['R'])/'sources'
PLY=BASE/'ply'
FILES={'train22.py','measure22.py','decompose22.py','variation22.py','certificate22.py','structure22.py',
       'horse_train.py','horse_recovery.py','horse22.py','archive22.py','test22.py','horse_audit.py','examples22.py','color22.py'}
def main():
    action=sys.argv[1]
    if action=='prepare':
        sys.path.insert(0,str(J.parents[1]/'gsn-v16/code'))
        from archive16 import restore
        from data15 import FIELDS,SCENES
        arg=argparse.ArgumentParser()
        arg.add_argument('--teacher',choices=FIELDS,nargs='+',default=FIELDS)
        arg.add_argument('--scene',choices=SCENES,nargs='+',default=SCENES)
        a=arg.parse_args(sys.argv[2:])
        for s in a.scene:
            for t in a.teacher:
                r=restore(s,t,PLY)
                print(s,t,r['ply_sha'],flush=True)
        return
    if action not in FILES:raise ValueError(action)
    if not PLY.is_dir():raise FileNotFoundError('prepare the local sources first')
    import fit20,fit19,export21,native_archive
    fit19.SHARED=BASE
    export21.U16=PLY
    native_archive.U16=PLY
    sys.argv=sys.argv[1:]
    runpy.run_path(str(J/action),run_name='__main__')
if __name__=='__main__':main()
