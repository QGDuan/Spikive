"""Fast checks for adapter exercise and destructive-process-free replay evidence."""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
from data15 import sha,job,SCENES,FIELDS
from export21 import J,ARMS
from native_archive import OLD,NEW,TAG,S,T

def exact_log(f):
    r={}
    for line in f.read_text().splitlines():
        s,t,arm,h=line.split()
        assert (s,t,arm) not in r
        r[s,t,arm]=h
    return r

def verify(partial=False):
    for lock in ('integration.lock','branches.lock','native/lock.sha256','native/projection.lock'):
        for line in (J/lock).read_text().splitlines():
            h,path=line.split('  ',1)
            assert sha((J/path).read_bytes())==h,path
    rows=pd.read_csv(J/'integration.csv')
    assert len(rows)==32 and not rows.duplicated(['scene','teacher']).any()
    assert set(rows.scene)==set(SCENES) and set(rows.teacher)==set(FIELDS)
    assert set(rows.script)=={sha((J/'integration21.py').read_bytes())}
    assert (rows.inputs==rows.uid_count).all()
    assert (rows.inputs+rows.cloned+rows.split-rows.native_culls==rows.live_rows).all()
    assert rows[['cloned','split','prevented','live_rows','uid_count','compressed_bytes']].min().min()>0
    expected={}
    for j in rows.itertuples():
        info=json.loads((J/'models'/(job(j.scene,j.teacher)+'.json')).read_text())
        assert j.initial_feature==info['feature'] and j.inputs==info['n_in']
        expected[j.scene,j.teacher,'D19']=info['base']
        for arm in ARMS:
            expected[j.scene,j.teacher,arm]=info['results'][arm]['ply_sha']
    print('Verified independent fields',len(rows))
    print(rows[['inputs','cloned','split','native_culls','prevented','live_rows','uid_count']].sum().to_string())
    print('Peak allocated MiB',rows.peak_mib.max())
    if partial:
        return
    assert exact_log(J/'logs/cold.log')==expected and len(expected)==128
    old=json.loads((OLD/'archive.json').read_text())
    names={(S,T,'Native30'):old['ply_sha']}
    for arm in ('Protected15','Protected30','Projected30'):
        names[S,T,arm]=json.loads((NEW/arm/'archive.json').read_text())['ply_sha']
    assert exact_log(J/'logs/cold_native.log')==names
    print('Verified exact cold replay logs for',len(expected),'local and',len(names),'native fields')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--integration-only',action='store_true')
    verify(p.parse_args().integration_only)
