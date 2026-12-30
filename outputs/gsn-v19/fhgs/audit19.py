"""Check the patched checkout and reconstruct the exact incoming files in a temporary directory.

Does not edit the checkout. No switch or automatic rollback action.
"""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
import os,sys,json,hashlib,gzip,subprocess,shutil,tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
P=Path(os.environ.get('PROJECT',Path(_sp_project)))

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(folder,info,state):
    for name,record in info.items():
        p=folder/name
        expected=record[state]
        if expected is None:
            assert not p.exists(),p
        else:
            assert p.is_file() and sha(p)==expected,(state,name)

def main():
    info=json.loads((D/'checkout.json').read_text())
    lib,=[k for k in info if k.endswith('.so')]
    verify(P,info,'after')
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        for name in info:
            (base/name).parent.mkdir(exist_ok=True,parents=True)
            shutil.copy2(P/name,base/name)
        subprocess.run(['git','apply','--reverse','--whitespace=nowarn',str(D/'checkout.patch')],cwd=base,check=True)
        (base/lib).write_bytes(gzip.decompress((D/'original.so.gz').read_bytes()))
        verify(base,info,'before')
        subprocess.run(['git','apply','--whitespace=error',str(D/'checkout.patch')],cwd=base,check=True)
        shutil.copyfile(P/lib,base/lib)
        verify(base,info,'after')
    print('SHA-256 round trip passed for 6 edited sources, 1 new test module and 1 local CUDA extension')
if __name__=='__main__':main()
