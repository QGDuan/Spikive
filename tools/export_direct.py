#!/usr/bin/env python3
"""Stage first-party source from the direct-model development workspace.
Dry run by default. Refuse to overwrite modified files in this checkout.
"""
import argparse
import hashlib
import subprocess
from pathlib import Path
from export_history import GENERATED, SUFFIXES, REPO, sanitize, validate

ARM=Path('outputs/spikive-01-direct')
WEB=Path('outputs/gsn-v01-direct-release/ray')
FOLDERS='code bench audit judge ops ui diagnostic'.split()

def paths(work):
    for folder in (WEB,*(ARM/sub for sub in FOLDERS)):
        for src in sorted((work/folder).iterdir()):
            if src.is_symlink() or not src.is_file() or src.suffix not in SUFFIXES:
                continue
            if src.name in GENERATED or src.name.startswith('boot'):
                continue
            assert src.resolve().relative_to(work).parent==folder
            yield src.relative_to(work)

def prepare(work,rel):
    raw=(work/rel).read_text(encoding='utf-8')
    text=sanitize(rel, raw)
    if rel==ARM/'code/base.py':
        # An import of the model is also used in the data-free unit tests.
        text=text.replace("scenes = sorted(read(PLAN)['scenes'])",
                          "scenes = sorted(read(PLAN)['scenes']) if PLAN.is_file() else []")
    if rel==ARM/'code/train.py':
        text=text.replace("    args=parser.parse_args()", "    args=parser.parse_args()\n    if not scenes: parser.error(f'Required training manifest is missing: {PLAN}')")
    text="\n".join(line if line.strip() else "" for line in text.splitlines()).rstrip()+"\n"
    validate(rel,text)
    return text.encode('utf-8')

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('workspace',type=Path)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    work=args.workspace.resolve(strict=True)
    assert work!=REPO and (work/WEB).is_dir() and (work/ARM).is_dir()
    batch={}
    for rel in paths(work):
        data=prepare(work,rel)
        d=REPO/rel
        assert d==d.resolve()
        if d.exists() and d.read_bytes()!=data:
            if subprocess.check_output(['git','status','--porcelain','--',str(rel)],cwd=REPO):
                raise RuntimeError(f'Local changes present: {rel}')
        batch[rel]=data
    assert ARM/'code/direct01.js' in batch and WEB/'worker29.js' in batch
    listing=''.join(hashlib.sha256(data).hexdigest()+'  '+str(rel)+'\n' for rel,data in sorted(batch.items()))
    print(len(batch),'reviewable source files;',sum(map(len,batch.values())),'bytes')
    if not args.write: print(listing); return
    for rel,data in batch.items():
        d=REPO/rel
        d.parent.mkdir(parents=True,exist_ok=True)
        d.write_bytes(data)
        if rel.suffix=='.sh': d.chmod(0o755)
    (REPO/'tools/direct.sha256').write_text(listing)

if __name__=='__main__':
    main()
