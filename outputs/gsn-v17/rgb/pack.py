"""Canonical camera-independent RGB deltas. All exports start from exact Joint16."""
from data15 import *
import zstandard as zstd
from datetime import datetime,timezone
BASE=Path(__file__).resolve().parent
OLD=BASE.parents[1]/'gsn-v16'
ARMS=('R17','C17','N17') # full; keep same accepted intercept only; no structural check
COLS=[6,7,8,9,10,11,24,25,26,39,40,41]
def digest(h,x):
    g=hashlib.sha256(h)
    g.update(x)
    return g.hexdigest()
def pack(a):
    # The once-quantized 16D proposal is canonical, not recomputed at replay.
    assert a.shape[1]==16 and a.dtype==np.float16 and np.isfinite(a).all()
    raw=np.ascontiguousarray(a.view('u1').reshape(len(a),16,2).transpose(1,2,0))
    return zstd.ZstdCompressor(level=4).compress(raw)
def unpack(blob,n):
    z=zstd.ZstdDecompressor().decompress(blob)
    return np.frombuffer(z,'u1').reshape(16,2,n).transpose(2,0,1).copy().view('<f2')[:,:,0]
def joint(sc,t,h,x):
    old=OLD/'joint/models'/job(sc,t)
    r=meta(old)
    assert digest(h,x)==r['source']
    z=zstd.ZstdDecompressor().decompress(old.with_suffix('.zst').read_bytes())
    delta=np.frombuffer(z,'u1').reshape(3,4,len(x)).transpose(2,0,1).copy().view('<u4')[:,:,0]
    y=x.copy()
    y.view('<u4')[:,6:9]+=delta
    assert digest(h,y)==r['ply_sha'] and sha(y[:,6:9])==r['dc_sha']
    return y
def apply_delta(a,y0,arm):
    assert arm in ARMS
    u=a.astype('f4')
    y=y0.copy()
    z=u[:,15:16] if arm!='N17' else 1
    if arm=='C17':
        y[:,6:9]+=u[:,12:15]*z
    else:
        y[:,COLS]+=u[:,:12]*z
    assert np.isfinite(y).all()
    return y
def invariant(x,y):
    return all(np.array_equal(x[:,a:b].view('u4'),y[:,a:b].view('u4'))for a,b in ((0,6),(12,24),(27,39),(42,110)))
def stamp():
    return datetime.now(timezone.utc).isoformat()
def write(path,data):
    assert not path.exists(),path
    tmp=path.with_suffix('.part');tmp.write_bytes(data);tmp.replace(path)
def read_model(sc,t,h,x):
    loc=BASE/'models'/job(sc,t)
    info=meta(loc);b=loc.with_suffix('.zst').read_bytes()
    assert info['scene']==sc and info['teacher']==t and sha(b)==info['payload_sha']
    assert sha(x[:,61:93])==info['feature_sha']
    y0=joint(sc,t,h,x)
    assert digest(h,y0)==info['joint_sha']
    return y0,unpack(b,len(x)),info
def lock_files():
    files=[BASE/k for k in ['directional.py','pack.py','train17.py','env.sh']]
    for sc in SCENES:
        for t in FIELDS:
            files.extend(BASE/'models'/(job(sc,t)+ext)for ext in ['.zst','.json'])
    return {str(p.relative_to(BASE)):sha(p.read_bytes())for p in files}
def check_lock():
    lock=json.loads((BASE/'lock.json').read_text())
    assert lock['files']==lock_files() and lock['main']=='R17'
    return lock
