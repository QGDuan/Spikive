"""Pair the archived pure decoder trace to each feature hash, independent of launch-time scratch files."""
from pathlib import Path
import csv,hashlib,json,os,sys
import numpy as np
here=Path(__file__).resolve().parents[1];metrics=here/'metrics'
tmp=Path(os.environ.get('D311','/dev/shm/gsn11/dino11'))
def read(path):
    with path.open(encoding='utf-8-sig',newline='')as fp:return list(csv.DictReader(fp))
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def run():
    refs={(r['scene'],r['mode']):r for r in read(metrics/'d311_factor_sources.csv')}
    assert len(refs)==32
    probes={(r['sc'],r['tag']):r for r in read(metrics/'d311_compare_proof.csv')}
    assert len(probes)==40
    raw=read(metrics/'d311_sources.csv')
    summary=[]
    for data in raw:
        sc=data['scene'];n=int(data['n'])
        old=here.parent/f'gsn-v10/ply/{sc}/dinov3.ply'
        ref=json.loads(old.with_suffix('.json').read_text())
        a=np.memmap(old,'<f4',mode='r',offset=ref['header'],shape=(n,110))
        assert data['sha']==refs[sc,'L']['sha']
        assert probes[sc,'V10']['sha']==data['previous_feature']==sha(a[:,61:93])
        assert sha(a[:,:61])==data['geometry_sha']
        valid=np.any(a[:,61:93]!=0,axis=1)
        for tag in ('S','SG','L','LG'):
            r=refs[sc,tag]
            assert r['sha']==probes[sc,tag]['sha'] and data['geometry_sha']==r['geometry_sha']
            p=tmp/f'features/{sc}_{tag}.bin'
            if p.is_file():
                v=np.fromfile(p,'<f4').reshape(n,32)
                assert sha(v)==r['sha'] and np.isfinite(v).all()
                assert np.array_equal(np.any(v!=0,axis=1),valid)
                assert np.allclose(np.linalg.norm(v,axis=1),valid,atol=2.e-6)
        if '--deployed' in sys.argv:
            target=here/f'ply/{sc}/dinov3.ply'
            info=json.loads(target.with_suffix('.json').read_text())
            arr=np.memmap(target,'<f4',mode='r',offset=info['header'],shape=(n,110))
            assert sha(arr[:,:61])==data['geometry_sha']
            choices=[t for t in ('S','SG','L','LG','V10')if probes[sc,t]['sha']==sha(arr[:,61:93])]
            assert len(choices)==1
            summary.append((sc,choices[0]))
    if summary:print('Detected released fields:',summary)
    ordered=read(metrics/'d311_V10_views.csv')
    for tag in ['S','SG','L','LG']:
        paired=read(metrics/f'd311_{tag}_views.csv')
        assert len(paired)==len(ordered)==761
        assert sum(v['source']=='True' for v in paired)==402
        for a,b in zip(ordered,paired):
            assert all(a[k]==b[k]for k in ['teacher','geometry','scene','direction','idx','click','src','x','y','picked','view','gt_px'])
    print('Verified five fixed-prompt branches, 32 new field hashes and all geometry hashes')
if __name__=='__main__':run()
