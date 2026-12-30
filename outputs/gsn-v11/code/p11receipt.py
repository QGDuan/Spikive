"""Pair full and quantized pulse runs, inspect ordered clicks and seed-level overlap."""
from pathlib import Path
import csv,hashlib,shutil,json,sys,os
import numpy as np
root=Path(__file__).resolve().parents[1]
tmp=Path(os.environ['P11_TMP'])
m=root/'metrics'
def read(path):
 with path.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def save(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='')as f:
    out=csv.DictWriter(f,list(rows[0]));out.writeheader();out.writerows(rows)
def digest(arr):return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()
def main(mode):
 native='U0'+mode;web='W11'+mode
 verified=[]
 for k,meta in json.loads((tmp/'keys.json').read_text()).items():
    sc=meta['scene'];teacher=meta['teacher']
    v=json.loads(((root if mode=='release' or teacher=='sam1' else root.parent/'gsn-v10')/f'ply/{sc}/{teacher}.json').read_text())
    assert v['geometry_sha']==meta['geometry_sha']
    manifest=json.loads((Path(os.environ.get('P11_PREVIEW',root/'ray/data10'))/'manifest.json').read_text())[sc+'-'+teacher]
    assert manifest['plySha']==v['ply_sha'] and manifest['featureSha']==v['feature_sha']
    assets=[]
    sparse=[]
    for a in [native,web]:
        path=tmp/f'ids/{k}_{a}.npz'
        raw=json.loads((tmp/f'raw/{k}_{a}.json').read_text())
        chk=raw['proof']
        assert chk['fieldPly']==v['ply_sha'] and chk['adjSha']==meta['adj']
        assets.append(chk)
        with np.load(path)as z:
            ids=z['ids'];ptr=z['offsets']
            assert chk['result']==digest(ids)
            assert np.array_equal(z['seeds'],meta['seeds'])
            sparse.append([(ids[i:j],wave)for i,j,wave in zip(ptr,ptr[1:],raw['waves'])])
    assert len(sparse[0])==len(sparse[1])==len(meta['seeds'])
    for i,((a,front),(b,steps))in enumerate(zip(*sparse)):
        overlap=np.intersect1d(a,b,assume_unique=True).size
        seed=meta['seeds'][i]
        assert (len(a)==len(b)==0 and seed<0) or a[0]==b[0]==seed
        union=len(a)+len(b)-overlap
        src,x,y=meta['coords'][i]
        verified.append(dict(scene=sc,teacher=teacher,idx=i,src=src,x=x,y=y,seed=seed,n_native=len(a),n_web=len(b),native=digest(a),web=digest(b),same=np.array_equal(a,b),same_wave=front==steps,overlap=overlap,jaccard=overlap/union if union else 1,ply=v['ply_sha']))
 assert len(verified)==1608
 save(m/f'p11_{mode}_pair.csv',verified)
 summaries=[]
 for a in [native,web]:
    vals=read(m/f'p11_{a}_views.csv')
    for who in ['mean','sam1','sam2','dinov3','radio']:
        rows=[r for r in vals if (r['teacher']==who or who=='mean')and r['source']=='True']
        assert len(rows)==(1608 if who=='mean'else 402)
        def time(key,p):return np.percentile([float(r[key])for r in rows],p)
        stats=[r for r in verified if r['teacher']==who or who=='mean']
        summaries.append(dict(method=a,teacher=who,clicks=len(rows),wall_mid=time('ms',50),wall_p95=time('ms',95),cpu_mid=time('cpu_ms',50),cpu_p95=time('cpu_ms',95),J=np.mean([r['jaccard']for r in stats]),ordered=sum(r['same']for r in stats)))
 save(m/f'p11_{mode}_speed.csv',summaries)
 print(summaries[0]);print(summaries[5])
if __name__=='__main__':main(sys.argv[1])
