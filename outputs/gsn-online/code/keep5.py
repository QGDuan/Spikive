"""Save the exact bits used by the reports before retiring local scratch."""
from audit5 import *
import zipfile,base64,concurrent.futures
from archive5 import rebuild,verify
def one(args):
    parent,arm,keys,file=args
    dest=OUT/'evidence'/parent/arm/file.name;dest.parent.mkdir(parents=True,exist_ok=True)
    with np.load(file) as a:
        subset={k:a[k].astype(bool) for k in keys}
    np.savez_compressed(dest,**subset)
    with np.load(dest) as a:
        for k,y in subset.items():assert np.array_equal(y,a[k])
    return len(keys)
def masks():
    jobs=[]
    for parent,arm,keys in [('masks','v5',['gt','guarded','joint','near']),('aligned_masks','v5',['aligned','aligned_scale']),
            ('aligned_masks','clean',['aligned_scale']),('relative_masks','v5',['relative']),('shared_masks','v5',['shared']),
            *[(f,a,[k]) for a in ('key','input','geo','mass')for f,k in [('masks','joint'),('relative_masks','relative')]]]:
        files=list((TMP/parent/arm).glob('*.npz'))
        assert len(files)==(113 if arm=='v5'else 18),(parent,arm,len(files))
        jobs.extend((parent,arm,keys,f)for f in files)
    with concurrent.futures.ThreadPoolExecutor(5)as pool:print('stored',sum(pool.map(one,jobs)),'planes')
def archives():
    files=sorted((OUT/'checkpoints').glob('*/*.zip'))
    assert len(files) in (26,29,30,33,40)
    rows=[]
    for f in files:
        with zipfile.ZipFile(f)as z:
            check=verify(z)
            arm=f.parent.name;sc=f.stem
            a=json.loads(z.read('success.json'));s=json.loads((OUT/f'models/training_{arm}_{sc}.json').read_text())
            assert a['model_sha256']==s['model_sha256']==hashlib.sha256(rebuild(z)).hexdigest()
            assert a['online']['sha256']==digest(OUT/f'models/{pref(arm)}{sc}.bin')
            assert a['online']['exact_inheritance']
            rows.append(dict(arm=arm,scene=sc,n=a['n'],files=len(check),bytes=f.stat().st_size,sha256=digest(f),ply=a['model_sha256'],policy=a['online']['sha256']))
            print('verified',arm,sc,flush=True)
    output('archives5',rows)
if __name__=='__main__':
    if 'masks'in sys.argv:masks()
    if 'archives'in sys.argv:archives()
