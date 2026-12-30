"""Isolated read/write namespace for the secondary optical-constraint intervention."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys,json,argparse,tempfile
from data15 import sha
import native_archive as case
from native_archive import R,S,T,TAG
from export21 import J

OUT=J/'budget'
WORK=R/'budget'
SOURCES={'Budget15':WORK/'k15000','Budget30':WORK/'ply'}
LOOPS={'Budget15':15000,'Budget30':30000}
META={'Budget15':'interim.json','Budget30':TAG+'.json'}

@contextmanager
def routed():
    with patch.object(case,'SOURCES',SOURCES),patch.object(case,'NEW',OUT):
        yield

def load(arm):
    assert arm in SOURCES
    with routed():
        return case.load(arm)

def pack(arm):
    k=LOOPS[arm]
    meta=(WORK/META[arm]).read_bytes()
    j=json.loads(meta)
    assert (j['scene'],j['teacher'],j['steps'])==(S,T,k)
    control=json.loads((case.NEW/(TAG+'.json')).read_bytes())
    for key in ('scene','teacher','source','train','train_grids','config','initial_feature','extent'):
        assert j[key]==control[key]
    assert j['budget']==sha((J/'budget.py').read_bytes()) and j['script']==sha((J/'budget21.py').read_bytes())
    # The trajectory CSV is atomically replaced every 100 steps. The 15k prefix remains immutable.
    tr=(WORK/(TAG+'.csv')).read_bytes().splitlines(keepends=True)
    prefix=b''.join(tr[:2+k//100])
    assert sha(prefix)==j['trajectory']
    with routed():
        case.pack(arm)
    p=OUT/arm
    for path,blob in ((p/'run.json',meta),(p/'trajectory.csv',prefix)):
        if path.exists():
            assert path.read_bytes()==blob
        else:path.write_bytes(blob)
    a=json.loads((p/'archive.json').read_text())
    if k==30000:
        assert a['ply_sha']==j['export']['ply_sha'] and a['u16_ids']==j['parent']
        assert a['feature_sha']==j['final_feature']
    print('Locked',arm,'with trajectory',j['trajectory'],flush=True)

def export(arm,dest):
    assert arm in SOURCES
    with routed():
        return case.export(arm,dest)

def cold(arms,dest,stage=False):
    from cold21 import restore
    with tempfile.TemporaryDirectory() as td:
        cache=Path(td)/'base'
        restore(S,T,cache)
        with patch.object(case,'U16',cache):
            for arm in arms:
                if stage:
                    out=SOURCES[arm]
                elif dest and len(arms)==1:
                    out=Path(dest)
                else:
                    out=Path(dest or td)/arm
                rec=export(arm,out)
                if stage:
                    p=WORK/META[arm]
                    if p.exists():raise FileExistsError(p)
                    p.write_bytes((OUT/arm/'run.json').read_bytes())
                print(arm,rec['ply_sha'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=(*SOURCES,'both'))
    group=p.add_mutually_exclusive_group()
    group.add_argument('--pack',action='store_true')
    group.add_argument('--export',type=Path)
    group.add_argument('--stage',action='store_true')
    a=p.parse_args()
    todo=list(SOURCES) if a.arm=='both' else [a.arm]
    if a.pack:
        for arm in todo:pack(arm)
    else:
        cold(todo,a.export,a.stage)
