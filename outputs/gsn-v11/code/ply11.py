"""Controlled field update only. Preserve V10 geometry, appearance and every archive column."""
from pack11 import *
base=Z/'ply';temp=Path('/dev/shm/gsn11/root/up/features')
def export(sc):
 rows=[]
 for t in TEACHERS:
    name=sc+'/'+t+'.ply'
    src=OLD/'ply'/name;dst=base/name
    dst.parent.mkdir(exist_ok=True,parents=True)
    meta=json.loads(src.with_suffix('.json').read_text())
    if t=='sam1':
        with open(src,'rb')as f:
            h=f.read(meta['header'])
            a=np.fromfile(f,'<f4').reshape(meta['n'],110)
        assert sha(a[:,:61])==meta['geometry_sha'] and sha(a[:,61:93])==meta['feature_sha']
        a[:,61:93]=np.fromfile(temp/(sc+'_U0.bin'),'<f4').reshape(meta['n'],32)
        m=list(csv.DictReader((Z/f'metrics/u11_sources_{sc}.csv').open(encoding='utf-8-sig')))
        assert next(r for r in m if r['mode']=='U0')['sha']==sha(a[:,61:93])
        digest=hashlib.sha256(h);digest.update(a)
        meta.update(feature_sha=sha(a[:,61:93]),ply_sha=digest.hexdigest())
        if not dst.exists():
            tmp=dst.with_suffix('.pending')
            with tmp.open('xb')as f:
                f.write(h);a.tofile(f);f.flush();os.fsync(f.fileno())
            tmp.replace(dst)
        assert sha(dst.read_bytes())==meta['ply_sha']
    elif not dst.exists():dst.symlink_to(os.path.relpath(src,dst.parent))
    assert dst.stat().st_size==meta['bytes']
    dst.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    rows.append(meta)
 print(sc,rows[0]['ply_sha'],flush=True)
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=2)as pool:rows=sum(pool.map(export,SCENES),[])
 with (base/'index.csv').open('w')as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
