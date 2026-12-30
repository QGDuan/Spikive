"""Losslessly persist RGB proposals and materialize one V5-compatible PLY.

    python code/ff8_pack.py pack
    python code/ff8_pack.py export garden impact /tmp/garden.ply

Export needs only NumPy, zstandard, the existing V5 relief archive/calibration
and render/ff8. No temporary grids, RGB training images, PyTorch or GPU.
"""
from pathlib import Path
import csv,hashlib,json,os,sys,zipfile
import zstandard as zstd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
V5=ROOT.parent/'gsn-online'
OUT=ROOT/'render/ff8'
STORE=OUT/'rgb'
MODES=('v5','rgb','analytic','constant','ff_geom','ff_dc','ff_joint','wiener','impact')
KEYS=('xyz','scale','quat','dc')
def digest(a):return hashlib.sha256(a if isinstance(a,bytes)else np.ascontiguousarray(a)).hexdigest()
def read_meta(sc):
    if not sc.isalnum() or not (OUT/f'{sc}.json').is_file():raise ValueError(sc)
    return json.loads((OUT/f'{sc}.json').read_text())
def split(x):
    return [x[:,:3],x[:,55:57],x[:,57:61],x[:,6:9].reshape(len(x),1,3)]
def source(sc):
    meta=read_meta(sc);n=meta['n']
    decoder=zstd.ZstdDecompressor()
    with zipfile.ZipFile(V5/f'checkpoints/relief/{sc}.zip')as z:
        raw=decoder.decompress(z.read('columns.zst'))
        head=z.read('header')
        assert 'feature.zst' in z.namelist()
        points=np.empty((n,110),'<f4')
        points[:,:61]=np.frombuffer(raw,'u1').reshape(61,4,n).transpose(2,0,1).copy().view('<f4').reshape(n,61)
        points[:,61:]=np.frombuffer(decoder.decompress(z.read('feature.zst')),'<f4').reshape(n,49)
        check=hashlib.sha256(head);check.update(points)
        assert check.hexdigest()==json.loads(z.read('success.json'))['model_sha256']
    with np.load(V5/f'models/aligned_dc_relief_{sc}.npz')as z:
        points[:,6:9]=z['dc'].reshape(-1,3)
    assert [digest(a)for a in split(points)]==meta['initial']
    return head,points
def joined(a):return np.column_stack([x.reshape(len(x),-1)for x in a]).view('<u4')
def encode(sc,initial,proposal):
    meta=read_meta(sc)
    assert [digest(a)for a in initial]==meta['initial'] and [digest(a)for a in proposal]==meta['rgb_hashes']
    delta=np.bitwise_xor(joined(initial),joined(proposal))
    data=delta.view('u1').T.copy()
    return zstd.ZstdCompressor(level=5).compress(data)
def decode(sc,initial):
    meta=read_meta(sc)
    assert [digest(a)for a in initial]==meta['initial']
    raw=zstd.ZstdDecompressor().decompress((STORE/f'{sc}.zst').read_bytes(),max_output_size=48*meta['n'])
    diff=np.frombuffer(raw,'u1').reshape(48,meta['n']).T.copy().view('<u4')
    matrix=np.bitwise_xor(joined(initial),diff).view('<f4')
    rgb=[a.reshape(b.shape)for a,b in zip(np.split(matrix,[3,5,9],1),initial)]
    assert [digest(x)for x in rgb]==meta['rgb_hashes']
    return rgb
def apply(sc,x,mode='impact'):
    if mode not in MODES:raise ValueError(mode)
    meta=read_meta(sc)
    base=split(x);rgb=decode(sc,base)
    invariant=digest(x[:,61:])
    if mode=='v5':return x
    if mode=='rgb':
        for a,b in zip(base,rgb):a[:]=b
    else:
        extra=mode in ('wiener','impact')
        filename=sc+('_risk'if extra else '')+'.npz'
        with np.load(OUT/'updates'/filename)as z:
            assert z['scene'].item()==sc
            weights=z['learned'if mode.startswith('ff_')else mode].astype('f4')
        if mode=='constant':weights=np.tile(weights,(len(x),1))
        if mode=='ff_geom':weights[:,1]=0.
        if mode=='ff_dc':weights[:,0]=0.
        assert weights.shape==(len(x),2) and weights.min()>=0 and weights.max()<=1
        for k,(a,b)in enumerate(zip(base,rgb)):a+=weights[:,int(k==3)].reshape((-1,)+(1,)*(a.ndim-1))*(b-a)
    assert digest(x[:,61:])==invariant
    assert digest(x[:,61:93])==meta['immutable']['_semantic']
    if mode=='ff_joint':assert [digest(a)for a in base]==meta['updated']
    return x
def pack():
    import ff8
    STORE.mkdir(parents=True,exist_ok=True)
    rows=[]
    for sc in ff8.plan:
        head,x=source(sc);initial=split(x)
        rgb=ff8.proposal(sc)
        data=encode(sc,initial,rgb)
        path=STORE/f'{sc}.zst';path.write_bytes(data)
        restored=decode(sc,initial)
        assert all(np.array_equal(a,b)for a,b in zip(restored,rgb))
        meta=read_meta(sc)
        record=dict(scene=sc,n=len(x),bytes=len(data),sha256=digest(data),semantics=meta['immutable']['_semantic'])
        for mode in MODES:
            test=apply(sc,x.copy(),mode)
            assert all(np.array_equal(a,b)for a,b in zip(ff8.apply(sc,initial,rgb,mode),split(test)))
            assert np.array_equal(test[:,3:6],x[:,3:6]) and np.array_equal(test[:,9:55],x[:,9:55])
            assert np.array_equal(test[:,61:],x[:,61:])
            h=hashlib.sha256(head);h.update(test);record[mode]=h.hexdigest()
            del test
        rows.append(record)
        print(sc,len(x),len(data),record['impact'],flush=True)
        del x,initial,rgb,restored
    ff8.write(ROOT/'metrics/ff8_pack.csv',rows)
def export(sc,mode,dest):
    header,x=source(sc);apply(sc,x,mode)
    check=hashlib.sha256(header);check.update(x)
    with (ROOT/'metrics/ff8_pack.csv').open(encoding='utf-8-sig')as f:
        row=next(r for r in csv.DictReader(f)if r['scene']==sc)
    assert check.hexdigest()==row[mode]
    with Path(dest).open('xb')as f:f.write(header);f.write(x)
    print(mode,sc,check.hexdigest(),dest)
if __name__=='__main__':
    if sys.argv[1]=='pack':pack()
    elif sys.argv[1]=='export':export(*sys.argv[2:])
    else:raise ValueError('pack | export')
