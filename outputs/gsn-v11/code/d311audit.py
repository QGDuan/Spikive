"""Post-run, independent point-file and per-frame checks without GT or external training data."""
from pathlib import Path
import json,os,csv,hashlib
import numpy as np
from d311fetch import D,variants
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def rows(path):
    with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
here=Path(__file__).resolve().parents[1];m=here/'metrics';old=here.parent/'gsn-v10'
def main():
    meta=rows(m/'d311_sources.csv');frames=rows(m/'d311_frames.csv')
    assert len(meta)==8 and len(frames)==120
    plan=json.loads((here.parent/'gsn-features/plan.json').read_text())
    expected={(a['scene'],a['view']):a for a in rows(old/'metrics/r10_extract_dinov3.csv')}
    assert set(expected)=={(a['scene'],a['view'])for a in frames} and len(expected)==len(frames)
    check=[]
    for a in meta:
        sc=a['scene'];ref=json.loads((old/f'ply/{sc}/dinov3.json').read_text())
        assert a['geometry_sha']==ref['geometry_sha'] and int(a['n'])==ref['n']
        assert a['weight_sha']==variants['L'][3] and a['revision']==variants['L'][0][1]
        point=np.memmap(old/'ply'/ref['path'],dtype='<f4',mode='r',offset=ref['header'],shape=(ref['n'],110))
        original=point[:,61:93]
        assert sha(original)==a['previous_feature']
        ff=D/f'features/{sc}_L.bin'
        if ff.is_file():latest=np.fromfile(ff,'<f4').reshape(-1,32)
        else:
            ply=here/f'ply/{sc}/dinov3.ply';v=json.loads(ply.with_suffix('.json').read_text())
            latest=np.memmap(ply,dtype='<f4',mode='r',offset=v['header'],shape=(ref['n'],110))[:,61:93]
        assert sha(latest)==a['sha'] and np.isfinite(latest).all()
        valid=np.any(original!=0,axis=1)
        assert np.array_equal(valid,np.any(latest!=0,axis=1)) and int(valid.sum())==int(a['nonzero'])
        err=np.abs(np.linalg.norm(latest,axis=1)-valid).max()
        assert err<2.e-6
        assert not np.any(np.all(original[valid]==latest[valid],1))
        cams=[q for q in frames if q['scene']==sc]
        with np.load(m/f'd311_pca_{sc}.npz')as z:
            assert z['views'].tolist()==plan[sc]['train']==[int(q['view'])for q in cams]
            assert not set(z['views'])&set(plan[sc]['test'])
            assert sha(z['mean'])==a['mean_sha'] and sha(z['W'])==a['W_sha']
            w=z['W'].astype(float);w/=np.linalg.norm(w,axis=1)[:,None]
            ortho=np.abs(w@w.T-np.eye(32)).max()
            assert ortho<1e-6
        for q in cams:
            rec=expected[sc,q['view']]
            assert q['rgb']==rec['source'] and q['H']==rec['H'] and q['W']==rec['W']
            assert int(q['channels'])==1024 and int(rec['C'])==384
        check.append(dict(scene=sc,n=len(latest),nonzero=int(valid.sum()),frames=len(cams),max_norm_error=err,pca_orthogonality_error=ortho,max_alignment_error=max(float(q['alignment_px'])for q in cams),allocated_mib=max(float(q['allocated_mib'])for q in cams),reserved_mib=max(float(q['reserved_mib'])for q in cams),sha=a['sha']))
    assert {a['scene'] for a in check}==set(plan)
    with (m/'d311_audit.csv').open('w',encoding='utf-8-sig')as f:
        writer=csv.DictWriter(f,list(check[0]));writer.writeheader();writer.writerows(check)
    print({k:sum(r[k]for r in check)for k in ['n','nonzero','frames']})
    print({k:max(r[k]for r in check)for k in ['max_norm_error','pca_orthogonality_error','max_alignment_error','allocated_mib','reserved_mib']})
if __name__=='__main__':main()
