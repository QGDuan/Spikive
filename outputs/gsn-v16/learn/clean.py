"""Discard only known transient products of this learner and its old-click replay."""
from pathlib import Path
from fit import R,SC,MODELS
def clean():
    assert R==Path('/dev/shm/gsn16/learn') and R.resolve()==R
    def remove(p):
        if p.is_file() and p.resolve()==p:p.unlink()
    for sc in SC:
        for model in MODELS:
            tag=sc+'_'+model
            for suffix in ['.idx','.gain']:remove(R/(tag+suffix))
            for name in ['static','plain','native','complete']:
                remove(R.parent/'eval/dev/out'/(tag+'_L'+name+'.npz'))
                if name!='complete':
                    for suffix in ['.npz','.json']:remove(R/name/(tag+suffix))
    for name in ['static','plain','native']:
        p=R/name
        if p.is_dir() and not p.is_symlink() and not any(p.iterdir()):p.rmdir()
    for kind in ['edge','edgecross']:
        for ext in ['.csv','.log']:remove(R/('native.'+kind+ext))
    remove(R/'assign.so')
if __name__=='__main__':clean()
