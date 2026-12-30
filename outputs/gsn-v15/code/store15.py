"""Persist exact full augmented PLYs and bit-reversible fixed-topology controls."""
from data15 import *
import time,shutil,zstandard as zstd
native=Z/'trained'
packs=Z/'archive/fixed'
cols=[0,1,2,6,7,8,54,55,56,57,58,59,60]
def digest(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def copy(src,to):
    to.parent.mkdir(exist_ok=True,parents=True)
    if not to.exists():
        temp=to.with_suffix('.part')
        shutil.copyfile(src,temp)
        assert digest(src)==digest(temp)
        temp.replace(to)
    assert digest(src)==digest(to)
def restore(sc,t,out=None):
    file=packs/f'{sc}_{t}.json';a=json.loads(file.read_text())
    src=V/f'ply/{sc}/{t}.ply'
    assert digest(src)==a['source']
    h,x=ply(src)
    payload=file.with_suffix('.zst').read_bytes();n=len(x)
    z=zstd.ZstdDecompressor().decompress(payload)
    v=np.frombuffer(z,dtype='u1').reshape(len(cols),4,n).transpose(2,0,1).copy().view('<u4')[:,:,0]
    y=x.copy();y[:,cols]=(y[:,cols].view('<u4')+v).view('<f4')
    d=hashlib.sha256(h);d.update(y)
    assert a['ply_sha']==d.hexdigest()
    if out is not None:
        final=save(out,sc,t,h,y,more=dict(arm='X15',source=a['source'],steps=a['steps']))
        assert final==a
    return len(y)
def fixed(sc,t):
    src=R/f'fixed/{sc}/{t}.ply'
    f=packs/f'{sc}_{t}.json';packs.mkdir(exist_ok=True,parents=True)
    tag=job(sc,t)
    if not f.is_file():
        h,x=ply(V/f'ply/{sc}/{t}.ply')
        h2,y=ply(src);assert h==h2
        vals=(y[:,cols].view('<u4')-x[:,cols].view('<u4')).copy(order='C')
        raw=vals.view('u1').reshape(len(x),len(cols),4).transpose(1,2,0).copy()
        data=zstd.ZstdCompressor(level=5).compress(raw)
        f.with_suffix('.zst').write_bytes(data)
        copy(src.with_suffix('.json'),f)
    restore(sc,t)
    return f.with_suffix('.zst').stat().st_size
def persist(sc,t):
    src=R/f'ply/{sc}/{t}.ply';dest=native/sc/(t+'.ply')
    if shutil.disk_usage(Z).free<src.stat().st_size+400_000_000:raise OSError('not enough room')
    for suffix in ('.ply','.parent.npy','.json'):
        copy(src.with_suffix(suffix),dest.with_suffix(suffix))
    m=meta(dest)
    assert m['ply_sha']==digest(dest)
    h,a=ply(dest)
    _,orig=ply(V/f'ply/{sc}/{t}.ply')
    p=np.load(dest.with_suffix('.parent.npy'))
    n=len(orig)
    assert sha(p)==m['parent_sha'] and np.array_equal(p[:n],np.arange(n))
    same=np.bincount(p)==1
    assert np.array_equal(orig[same,61:93],a[:n,61:93][same])
    assert np.array_equal(orig[p,9:54],a[:,9:54])
    assert np.array_equal(orig[p,93:],a[:,93:])
    return m
def main():
    pending=[(s,t)for s in SCENES for t in FIELDS]
    while pending:
        for s,t in pending.copy():
            if not (R/f'ply/{s}/{t}.json').exists()or not (R/f'fixed/{s}/{t}.json').exists():continue
            if not (Z/f'metrics/{job(s,t)}_train.json').exists():continue
            m=persist(s,t);n=fixed(s,t);pending.remove((s,t))
            print('verified',s,t,m['bytes'],n,shutil.disk_usage(Z).free)
        if pending:time.sleep(5)
    rows=[meta(native/f'{s}/{t}.ply')for s in SCENES for t in FIELDS]
    dump(native/'index.csv',rows)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    elif sys.argv[1]=='check':
        for s in SCENES:
            for t in FIELDS:
                p=Z/f'ply/{s}/{t}.ply';assert digest(p)==meta(p)['ply_sha']
                n=restore(s,t)
                print('verified',s,t,n)
    elif sys.argv[1]=='restore':
        targets=sys.argv[2:]or SCENES
        for s in targets:
            assert s in SCENES
            for t in FIELDS:print('restored',s,t,restore(s,t,R/'fixed'))
