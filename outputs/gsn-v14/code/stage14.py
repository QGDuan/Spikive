"""Promote only new immutable weights and metadata into the local build."""
import os,json,shutil,hashlib
from pathlib import Path
Z=Path(__file__).resolve().parents[1];src=Path(os.environ['R12'])/'pkg';root=Z/'ray'
man=json.loads((src/'ray/data10/manifest.json').read_bytes())
def replace(a,b):
    assert a.resolve()!=b.resolve()
    tmp=b.with_suffix('.next');shutil.copyfile(a,tmp);tmp.replace(b)
for k,v in man.items():
    if k.endswith('-syn'):
        for name in v['parts']:
            path=root/'data10'/name
            if not path.exists():replace(src/'ray/data10'/name,path)
    assert hashlib.sha256(b''.join((root/'data10'/name).read_bytes()for name in v['parts'])).hexdigest()==v['sha']
shutil.copytree(src/'models',Z/'models',dirs_exist_ok=True)
shutil.copytree(src/'metrics',Z/'metrics',dirs_exist_ok=True)
for name in ('data10/manifest.json','boot12.js'):replace(src/'ray'/name,root/name)
