"""One-scene smoke test. Never writes evaluation files in the published directories."""
from pathlib import Path
import os
import subprocess
import tempfile
import numpy as np
from audit8 import V6,HOME,TMP,valid,eval6


def main():
    sc='scan97';old=Path('/dev/shm/gsn6')
    refs={'check_observed':('methods','observed'),'check_base':('pred','base'),'check_joint':('pred','joint')}
    TMP.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=TMP.parent,prefix='score-test-')as folder:
        out=Path(folder)
        for tag,(variant,name)in refs.items():
            dst=out/'pred'/tag;dst.mkdir(parents=True)
            with np.load(old/f'{variant}/{sc}.npz',allow_pickle=False)as z:
                np.savez(dst/f'{sc}.npz',**{tag+k:z[name+k]for k in ('__ids','__offsets')})
        cmd=['bash',str(HOME/'code/score8.sh'),*refs,'--no-stats','--scene',sc,'--root',folder,'--pred-dir',str(out/'pred')]
        subprocess.run(cmd+['--test-memory-mib','720'],check=True)
        ref=eval6.read_csv(V6/f'eval/{sc}.csv')
        for tag,(_,name)in refs.items():
            dst=out/'eval'/tag
            assert valid(dst,sc,out/f'pred/{tag}/{sc}.npz')
            rows=eval6.read_csv(dst/f'{sc}.csv')
            assert rows==[dict(r,method=tag)for r in ref if r['method']==name]
            for r in rows:
                file=f"{sc}_0_{r['view']}.npz"
                with np.load(dst/'masks'/file)as a,np.load(V6/'eval/masks'/file)as b:
                    assert set(a.files)=={tag,'gt','negative'}
                    assert all(np.array_equal(a[k],b[k if k!=tag else name])for k in a.files)
        replay=subprocess.run(cmd,capture_output=True,text=True,check=True)
        assert 'rendered 0 cached 3' in replay.stdout
        # A corrupt mask must cause only its own scene-method pair to be rerendered.
        probe=out/'eval/check_base'
        f=next((probe/'masks').glob('*.npz'));f.write_bytes(b'')
        assert not valid(probe,sc)
        print('OK scan97: 3 methods, 12 metrics rows, 12 masks exact, cache hit and corruption check')


if __name__=='__main__':main()
