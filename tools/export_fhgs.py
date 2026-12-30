"""Capture the FHGS changes without copying third party libraries or checkpoints."""
from pathlib import Path
import argparse,hashlib,shutil,subprocess

ROOT=Path(__file__).resolve().parents[1]
BASE='40b0de2ae1f4c42a25c3a5b89bf3b406fa9a5c76'
def export(source):
    d=ROOT/'fhgs'
    d.mkdir(exist_ok=True)
    def git(*args):
        return subprocess.check_output(['git','-C',str(source),*args])
    assert git('rev-parse','HEAD').decode().strip()==BASE
    # Keep the native CUDA extension a patch over the original tree.
    diff=git('diff','--no-ext-diff','--no-color',BASE,'--','config','core','libs/non_diff_mechanism','pointcloud','tests','utils')
    assert not any(p in diff for p in (b'/home/',b'/media/',b'GIT binary patch'))
    (d/'fhgs.patch').write_bytes(diff)
    extra=list((source/'core/gsn_features').glob('*.py'))+[source/'core/viewer/gsn_plugin.py']
    extra.extend(source/'tests'/('test_'+name+'.py') for name in ('feature_grids','fhgs_loss','livo_integration','refined_grid','snn_placeholders'))
    for p in sorted(extra):
        assert p.is_file() and not p.is_symlink()
        dst=d/p.relative_to(source)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,dst)
    lines=[]
    for p in sorted(extra+[source/item for item in git('diff','--name-only',BASE,'--','config','core','libs/non_diff_mechanism','pointcloud','tests','utils').decode().splitlines()]):
        lines.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(source)))
    (d/'changes.sha256').write_text('\n'.join(lines)+'\n')
    print(len(lines),'source changes based on',BASE)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('source',type=Path)
    export(a.parse_args().source.resolve())
