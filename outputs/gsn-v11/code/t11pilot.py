"""Uniform no-replacement PLY neuron activity sampler. Uses no clicks, images, GT or evaluation tables."""
from pathlib import Path
import hashlib,os,tempfile,numpy as np,subprocess,json,sys
here=Path(__file__).resolve().parent
root=here.parents[1]/'gsn-v10'
dst=Path(os.environ.get('T11_LEARN','/dev/shm/gsn11/learn'))
def digest(x):return hashlib.sha256(x).hexdigest()
def sample(sc,t,count):
    dst.mkdir(parents=True,exist_ok=True)
    key=f'{sc}_{t}'
    path=dst/(key+'.npz')
    meta=json.loads((root/f'ply/{sc}/{t}.json').read_text())
    n=meta['n']
    x=np.memmap(root/'ply'/meta['path'],dtype='<f4',mode='r',offset=meta['header'],shape=(n,110))
    f=x[:,61:93].copy()
    assert digest(f)==meta['feature_sha']
    valid=np.isfinite(f).all(1)&(np.einsum('ij,ij->i',f,f)>1e-10)
    rng=np.random.Generator(np.random.PCG64(1107))
    seq=rng.permutation(n)
    skip=int(os.environ.get('T11_SKIP','0'))
    assert skip>=0
    filtered=seq[valid[seq]]
    p=filtered[skip:skip+count].astype('<i4')
    if skip:
        prior=Path(os.environ.get('T11_BASE','/dev/shm/gsn11/learn'))/(key+'.npz')
        with np.load(prior)as z:
            assert np.array_equal(z['seeds'],filtered[:skip])
            assert np.intersect1d(p,z['seeds']).size==0
            assert prior.resolve()!=path.resolve()
    del f,x
    assert len(p)==count
    with tempfile.TemporaryDirectory(dir=dst,prefix=key+'_')as scratch:
        q=Path(scratch);p.tofile(q/'seeds')
        subprocess.run(['node',str(here/'t11pilot.cjs'),sc,t,str(q)],check=True)
        h=json.loads((q/'proof.json').read_text())
        assert h['Ply']==meta['ply_sha'] and h['n']==n
        row=np.fromfile(q/'row','<i8');ids=np.memmap(q/'ids','<i4',mode='r')
        assert len(row)==len(p)+1 and row[-1]==len(ids) and row[0]==0 and (np.diff(row)>0).all()
        assert np.array_equal(ids[row[:-1]],p)
        proof=h|dict(valid=int(valid.sum()),count=len(p),events=len(ids),minimum=int(np.diff(row).min()),median=float(np.median(np.diff(row))),maximum=int(np.diff(row).max()),singletons=int((np.diff(row)==1).sum()),rng='PCG64-1107',skip=skip,seeds=digest(p),row=digest(row),ids=digest(ids))
        np.savez(q/'out.npz',seeds=p,row=row,ids=ids)
        (q/'proof.json').write_text(json.dumps(proof))
        (q/'proof.json').replace(dst/(key+'.json'))
        (q/'out.npz').replace(path)
        print('ready',key,len(ids),flush=True)
if __name__=='__main__':sample(sys.argv[1],sys.argv[2],int(sys.argv[3]))
