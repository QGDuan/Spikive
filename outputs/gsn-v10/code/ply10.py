"""Restore independent full-precision trained models, check feature ordering, record lineage."""
from pathlib import Path
import hashlib,os,csv,time,sys,shutil,json
import numpy as np
from r10_pack import restore,base,ROOT,SCENES,STORE
out=ROOT/'ply'
def own(sc,t):
    folder=out/sc;folder.mkdir(parents=True,exist_ok=True)
    file=folder/(t+'.ply')
    target=folder/(t+'.json')
    if target.exists() and file.exists():
        info=json.loads(target.read_text())
        if file.stat().st_size==info['bytes'] and digest(file)==info['ply_sha']:return info
        raise ValueError(f'Changed existing file {file}')
    if not (STORE/sc/f'{t}.json').exists()or not(STORE/sc/'reliability.json').exists():return
    if file.exists():raise ValueError('Refusing to overwrite '+str(file))
    h,a=restore(sc,'safe_'+t)
    assert a.shape[1]==110 and a.dtype==np.float32 and np.isfinite(a).all()
    check=json.loads((STORE/sc/f'{t}.json').read_text())
    sha=base.file_digest(h,a)
    enc=base.sha(a[:,61:93])
    assert enc==check['feature_sha']
    assert shutil.disk_usage(ROOT).free>int(a.nbytes+900e6),'Reserve space for training'
    tmp=file.with_suffix('.partial')
    with tmp.open('xb') as f:
        f.write(h);a.tofile(f);f.flush();os.fsync(f.fileno())
    assert digest(tmp)==sha
    mm=np.memmap(tmp,'<f4',mode='r',offset=len(h),shape=a.shape)
    assert base.sha(mm[:,61:93])==enc and np.array_equal(a,mm)
    info=dict(scene=sc,teacher=t,n=len(a),bytes=tmp.stat().st_size,header=len(h),ply_sha=sha,
        geometry_sha=base.sha(a[:,:61]),feature_sha=enc,path=f'{sc}/{t}.ply')
    tmp.replace(file);target.write_text(json.dumps(info,indent=2))
    print(sc,t,sha[:14],enc[:14],file.stat().st_size,flush=True)
    return info
def digest(f):
    h=hashlib.sha256()
    with f.open('rb')as file:
        for data in iter(lambda:file.read(4*1024**2),b''):h.update(data)
    return h.hexdigest()
def run(watch):
    models={}
    for _ in range(350):
        for sc in SCENES:
            for t in ('sam1','sam2','dinov3','radio'):
                if (sc,t) in models:continue
                r=own(sc,t)
                if r:
                    models[sc,t]=r
                    with (out/'index.tmp').open('w')as f:
                        w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows(models.values())
                    (out/'index.tmp').replace(out/'index.csv')
        for key in ('feature_sha','geometry_sha','ply_sha'):
            assert len(set(v[key]for v in models.values()))==len(models),key
        if len(models)==32:print('OK',len(models),sum(r['bytes']for r in models.values()));return
        if not watch:break
        time.sleep(7)
    raise RuntimeError('Missing models '+str(32-len(models)))
if __name__=='__main__':run('--watch'in sys.argv)
