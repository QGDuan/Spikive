"""Read one teacher at a time, no benchmark dependency."""
from pathlib import Path
import zipfile,json,hashlib,os,sys,time
import numpy as np
K=2048
root=Path(__file__).resolve().parent
base=root.parents[1]/'gsn-v12'
cache=Path(os.environ.get('T','/dev/shm/gsn13/boundary'))
def sh(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def load(sc,t,names=('linked','contrast','assoc','link24','hsmall','hlarge','hwide')):
    meta=json.loads((base/f'ply/{sc}/{t}.json').read_text())
    assert (meta['teacher'],meta['scene'])==(t,sc)
    c=None;maps={}
    with zipfile.ZipFile(base/'models/linked12.zip')as w,zipfile.ZipFile(base/'metrics/self12_weights.zip')as h:
        for name in names:
            key=f'{name}/{sc}_{t}'
            z=h if name in ('link24','hsmall','hlarge','hwide','heat24')else w
            info=json.loads(z.read(key+'.json'))
            assert (info['teacher'],info['scene'],info['feature'])==(t,sc,meta['feature_sha'])
            a=np.frombuffer(z.read(key+'.aff'),'u1').reshape(K,K)
            k=np.frombuffer(z.read(key+'.idx'),'<u2')
            assert (sh(a),sh(k))==(info['W'],info['idx']) and len(k)==meta['n']
            if c is None:c=k
            assert np.array_equal(c,k)
            maps[name]=a
    return meta,c,maps

def cloud(meta):
    sc,t=meta['scene'],meta['teacher']
    a=np.memmap(base/f'ply/{sc}/{t}.ply',dtype='<f4',offset=meta['header'],mode='r',shape=(meta['n'],110))
    f=a[:,61:93].copy();g=a[:,:61].copy()
    assert sh(f)==meta['feature_sha']and sh(g)==meta['geometry_sha']
    return f,g
scenes='room lounge scan24 scan97 horse bonsai truck garden'.split()
teachers='dinov3 radio sam1 sam2'.split()
def save(sc,t,c,meta,kind,W,**extra):
    assert W.shape==(K,K) and W.dtype=='u1'
    np.fill_diagonal(W,255);W[:,0]=W[0]=0
    info=dict(scene=sc,teacher=t,n=len(c),idx=sh(c),W=sh(W),feature=meta['feature_sha'],geometry=meta['geometry_sha'],density=float((W>0).mean()))
    info.update(extra)
    dst=cache/'learn'/kind/f'{sc}_{t}'
    dst.parent.mkdir(exist_ok=True,parents=True)
    c.tofile(dst.with_suffix('.idx'));W.tofile(dst.with_suffix('.aff'));dst.with_suffix('.json').write_text(json.dumps(info))
