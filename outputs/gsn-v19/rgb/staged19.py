"""Run a script with one authenticated U16 restored at a time into our own temporary directory."""
from pathlib import Path
import os,sys,runpy,tempfile
import common19
from export18 import restore
def main():
    args=sys.argv[1:]
    allowed=['dc19.py','heads19.py','eval19.py','edges19.py','timing19.py','smoke']
    if not args or args[0] not in allowed:raise SystemExit(str(allowed))
    original_read=common19.read19
    tmp=None
    def demand(s,t):
        nonlocal tmp
        if tmp is None or not (Path(tmp.name)/s/(t+'.ply')).exists():
            if tmp is not None:tmp.cleanup()
            tmp=tempfile.TemporaryDirectory(dir=common19.R/'tmp')
            common19.DATA=Path(tmp.name)
            restore(s,t,common19.DATA)
        return original_read(s,t)
    try:
        common19.read19=demand
        if args[0]=='smoke':
            for s in ('scan97','room'):
                p,h,x,y,info=demand(s,'sam1')
                assert (common19.digest(h,y)==info['results']['R18']['ply_sha'])
                print(s,len(x),info['results']['R18']['ply_sha'])
        else:
            sys.argv=args
            runpy.run_path(str(common19.ROOT19/args[0]),run_name='__main__')
    finally:
        if tmp is not None:tmp.cleanup()
if __name__=='__main__': main()
