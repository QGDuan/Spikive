"""Seal all models of an endpoint cohort and its complete evaluation protocol before opening the held split."""
from pathlib import Path
import json,hashlib,datetime,argparse
J=Path(__file__).resolve().parent
MODES=('FrozenShort','Frozen15','Frozen30')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def seal(mode):
    paths=[]
    for folder,ext in [('models',['json','zst']),('color',['json','npz','zst']),('head',['json','npz'])]:
        names=set()
        for suffix in ext:
            files=sorted((J/folder/mode).glob('*.'+suffix))
            assert len(files)==(32 if mode=='FrozenShort'else 2),(mode,folder,suffix,len(files))
            if names:assert names=={f.stem for f in files}
            names={f.stem for f in files}
            paths.extend(files)
    for fname in ['launch.sha256','color.sha256','head.sha256','score.sha256']:
        paths.append(J/fname)
        for line in (J/fname).read_text().splitlines():
            checksum,key=line.split()
            assert digest(J/key)==checksum
    result={str(p.relative_to(J)):digest(p)for p in paths}
    target=J/'locks'/(mode+'.json')
    if target.exists():
        assert json.loads(target.read_text())['hashes']==result
    else:
        target.parent.mkdir(parents=True,exist_ok=True)
        clock=datetime.datetime.now(datetime.timezone.utc).isoformat()
        target.write_text(json.dumps(dict(mode=mode,utc=clock,hashes=result),indent=1))
    print(mode,'SEALED',len(paths),digest(target),flush=True)
    return digest(target)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=MODES)
    seal(p.parse_args().mode)

