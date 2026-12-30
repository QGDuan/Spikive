"""U16 -> Joint16 -> R17 -> R18. Lossless uint32 differences on the RGB DC columns only."""
from data15 import *
import zstandard as zstd, importlib.util
BASE=Path(__file__).resolve().parent
OLD=BASE.parents[1]/'gsn-v17/rgb'
spec=importlib.util.spec_from_file_location('rgb17_pack',OLD/'pack.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
digest=old.digest;stamp=old.stamp;write=old.write
ARMS=('S18','P18','R18')
def pack(proposals,y0):
    diff=np.stack([a.view('<u4')-y0[:,6:9].view('<u4') for a in proposals])
    assert diff.shape==(len(ARMS),len(y0),3)
    raw=np.ascontiguousarray(diff.view('u1').reshape(len(ARMS),len(y0),3,4).transpose(0,2,3,1))
    return zstd.ZstdCompressor(level=5).compress(raw)
def unpack(blob,n):
    z=zstd.ZstdDecompressor().decompress(blob)
    return np.frombuffer(z,'u1').reshape(len(ARMS),3,4,n).transpose(0,3,1,2).copy().view('<u4')[:,:,:,0]
def invariant(a,b):
    return all(np.array_equal(a[:,i:j].view('u4'),b[:,i:j].view('u4')) for i,j in ((0,6),(12,24),(27,39),(42,110)))
def only_dc(a,b):
    return all(np.array_equal(a[:,i:j].view('u4'),b[:,i:j].view('u4')) for i,j in ((0,6),(9,110)))
def apply_delta(a,y0,arm='R18'):
    assert arm in ARMS
    y=y0.copy()
    y.view('<u4')[:,6:9]+=a[ARMS.index(arm)]
    assert np.isfinite(y[:,6:9]).all()
    return y
def read_model(sc,t,h,x):
    f0,c,prior=old.read_model(sc,t,h,x)
    y0=old.apply_delta(c,f0,'R17')
    loc=BASE/'models'/job(sc,t)
    info=meta(loc);b=loc.with_suffix('.zst').read_bytes()
    assert info['scene']==sc and info['teacher']==t and sha(b)==info['payload_sha']
    assert sha(x[:,61:93])==info['feature_sha']
    assert digest(h,y0)==prior['results']['R17']['ply_sha']==info['base_sha']
    return y0,unpack(b,len(x)),info
def lock_files():
    files=[BASE/k for k in ['field18.py','family.py','optical_kernel.py','inverse18.py','gradient18.py','pack18.py','train18.py','env.sh','eval18.py','export18.py']]
    for sc in SCENES:
        for t in FIELDS:
            files.extend(BASE/'models'/(job(sc,t)+ext)for ext in ['.zst','.json'])
    return {str(p.relative_to(BASE)):sha(p.read_bytes())for p in files}
def check_lock():
    old.check_lock()
    lock=json.loads((BASE/'lock.json').read_text())
    assert lock['base_lock']==sha((OLD/'lock.json').read_bytes())
    assert lock['files']==lock_files() and lock['main']=='R18'
    return lock
