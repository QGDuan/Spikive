"""Frozen split topology, diagnostic log-scale interventions only."""
from pack18 import BASE,sha,job,meta,SCENES,FIELDS,check_lock
import zstandard as zstd,numpy as np
import json
ROOT=BASE/'scale'
STORED=('pure','rgb','joint')
INTERVENTIONS=('pure','reverse','rgb','joint')
def encode(steps):
    a=np.stack(steps).astype('<f2')
    assert a.shape[0]==len(STORED) and a.shape[2]==2 and np.isfinite(a).all()
    u=np.ascontiguousarray(a.view('u1').reshape(len(STORED),-1,2,2).transpose(0,2,3,1))
    return zstd.ZstdCompressor(level=5).compress(u)
def decode(payload,n):
    a=zstd.ZstdDecompressor().decompress(payload)
    return np.frombuffer(a,'u1').reshape(len(STORED),2,2,n).transpose(0,3,1,2).copy().view('<f2')[:,:,:,0].astype('<f4')
def apply_scale(x,deltas,arm):
    assert arm in INTERVENTIONS
    step=-deltas[0] if arm=='reverse' else deltas[STORED.index(arm)]
    return x[:,55:57]+step
def read_scale(sc,t,field_x,arm):
    tag=ROOT/'models'/job(sc,t)
    info=meta(tag)
    raw=tag.with_suffix('.zst').read_bytes()
    assert info['scene']==sc and info['teacher']==t and info['payload']==sha(raw)
    assert info['feature']==sha(field_x[:,61:93])
    assert info['optics']==sha(field_x[:,54:61]) and info['xyz']==sha(field_x[:,:3])
    result=apply_scale(field_x,decode(raw,len(field_x)),arm)
    assert sha(result)==info['log_scale_hash'][arm]
    return result
def roster():
    paths=[BASE/k for k in ('scale_pack.py','scale_fit.py','scale_test.py')]
    paths.extend(ROOT/'models'/(job(sc,t)+ext) for sc in SCENES for t in FIELDS for ext in ('.json','.zst'))
    return {str(x.relative_to(BASE)):sha(x.read_bytes()) for x in paths}
def scale_lock():
    check_lock()
    lock=json.loads((ROOT/'lock.json').read_text())
    assert lock['base']==sha((BASE/'lock.json').read_bytes()) and lock['files']==roster()
    return lock
