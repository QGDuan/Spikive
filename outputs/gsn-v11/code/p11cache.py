"""Reconstruct the original 17-level pure-pulse inputs in RAM, independent of current web backbones."""
from pathlib import Path
import os,json,csv
from concurrent.futures import ProcessPoolExecutor
tmp=Path(os.environ['P11_TMP'])/'pure17'
os.environ['RVQ11_HOME']=str(tmp)
from vq11 import upgrade,Z,OLD,packs
from u11vq import encode

def historical_info(scene,teacher):
    base=Z if teacher=='sam1' else OLD
    info=json.loads((base/f'ply/{scene}/{teacher}.json').read_text())
    return info

def job(pair):
    sc,t=pair;tag=sc+'-'+t
    m=historical_info(sc,t)
    if t=='sam1':encode(sc)
    else:upgrade(tag)
    entry=json.loads((tmp/(tag+'.json')).read_text())
    entry.update(teacher=t,plySha=m['ply_sha'],featureSha=m['feature_sha'],geometrySha=m['geometry_sha'],levels=17)
    return tag,entry

def main():
    with (Z/'metrics/p11_release.csv').open(encoding='utf-8-sig')as f:
        traces=[r for r in csv.DictReader(f)if r['tag']=='W11symmetric']
    pairs=[(r['sc'],r['teacher'])for r in traces]
    assert len(traces)==32 and len(set(pairs))==32
    for r in traces:assert historical_info(r['sc'],r['teacher'])['ply_sha']==r['fieldPly']
    base={}
    for tag,m in packs.items():
        if not tag.endswith(('-geo','-gs','-pose')):continue
        if tag.endswith('-geo'):
            m=dict(m,map={k:v for k,v in m['map'].items() if k=='adj'or k.startswith('pick')})
        base[tag]=m
        for part in m['parts']:
            target=OLD/'ray/data10'/part
            if not (tmp/part).exists():(tmp/part).symlink_to(target)
    with ProcessPoolExecutor(4)as pool:base.update(pool.map(job,pairs))
    assert len(base)==80
    with (Z/'metrics/p11_codec.csv').open(encoding='utf-8-sig')as f:
        expected=list(csv.DictReader(f))
    assert len(expected)==32
    for row in expected:
        m=base[row['tag']]
        assert all(m[key]==row[key] for key in ('sha','plySha','featureSha')),row['tag']
    (tmp/'manifest.json').write_text(json.dumps(base))
if __name__=='__main__':main()
