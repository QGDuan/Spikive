"""Pack only new information. Restore verifies the exact source and output hashes."""
from data16 import *
import zstandard as zstd, time, shutil, argparse, base64
def digest(f):
    h=hashlib.sha256()
    with f.open('rb')as stream:
        for block in iter(lambda:stream.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def pack(s,t):
    target=Z/'archive'/job(s,t)
    p=LIVE/s/(t+'.ply'); q=V/'ply'/s/(t+'.ply')
    _,x=ply(q);h,y=ply(p)
    m=meta(p);parent=np.load(p.with_suffix('.parent.npy'))
    assert sha(parent)==m['parent_sha'] and m['ply_sha']==digest(p)
    assert len(parent)==len(y)>len(x) and np.array_equal(parent[:len(x)],np.arange(len(x)))
    assert parent.min()==0 and parent.max()<len(x)
    a=x[parent].view('<u4');b=y.view('<u4')
    assert np.array_equal(a[:,61:93],b[:,61:93])
    cols=np.flatnonzero(np.any(a!=b,axis=0))
    assert np.all(cols<61)
    w=np.ascontiguousarray(b[:,cols]-a[:,cols])
    g=np.ascontiguousarray(w.view('u1').reshape(len(y),len(cols),4).transpose(1,2,0))
    raw=parent[len(x):].tobytes()+g.tobytes()
    z=zstd.ZstdCompressor(level=5).compress(raw)
    assert shutil.disk_usage(Z).free>len(z)+300_000_000
    d=dict(meta=m,n0=len(x),source=digest(q),cols=cols.tolist(),header=base64.b64encode(h).decode(),dtype=parent.dtype.str,packed=len(z),digest=sha(z))
    for suffix,saved in [('.zst',z),('.json',json.dumps(d,indent=1).encode())]:
        target.with_suffix('.part').write_bytes(saved);target.with_suffix('.part').replace(target.with_suffix(suffix))
    return d
def restore(s,t,out=None):
    target=Z/'archive'/job(s,t)
    d=json.loads(target.with_suffix('.json').read_text());m=d['meta']
    q=V/'ply'/s/(t+'.ply')
    assert d['source']==digest(q)
    _,x=ply(q)
    blob=target.with_suffix('.zst').read_bytes();assert sha(blob)==d['digest']
    z=zstd.ZstdDecompressor().decompress(blob)
    n=m['n'];n0=d['n0'];cols=d['cols'];p=np.arange(n,dtype=d['dtype'])
    p[n0:]=np.frombuffer(z,dtype=d['dtype'],count=n-n0)
    assert sha(p)==m['parent_sha']
    y=x[p];w=np.frombuffer(z,dtype='u1',offset=(n-n0)*p.itemsize).reshape(len(cols),4,n)
    delta=w.transpose(2,0,1).copy().view('<u4')[:,:,0]
    y.view('<u4')[:,cols]+=delta
    h=base64.b64decode(d['header'])
    hasher=hashlib.sha256(h);hasher.update(y)
    assert hasher.hexdigest()==m['ply_sha'] and sha(y[:,61:93])==m['feature_sha']
    if out:
        dest=Path(out)/s/(t+'.ply');dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():
            assert digest(dest)==m['ply_sha']
        else:
            with dest.with_suffix('.part').open('wb') as f:f.write(h);y.tofile(f)
            dest.with_suffix('.part').replace(dest)
        np.save(dest.with_suffix('.parent.npy'),p)
        dest.with_suffix('.part').write_text(json.dumps(m,indent=1));dest.with_suffix('.part').replace(dest.with_suffix('.json'))
    return dict(scene=s,teacher=t,n0=n0,n=n,extra=n-n0,bytes=m['bytes'],compressed=d['packed'],source=d['source'],ply_sha=m['ply_sha'],parent_sha=m['parent_sha'],feature_sha=m['feature_sha'],frozen=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('action',choices=['follow','check','restore'])
    cli.add_argument('--scene',choices=SCENES);cli.add_argument('--teacher',choices=FIELDS);cli.add_argument('--out',default=LIVE,type=Path)
    a=cli.parse_args();tasks=[(s,t)for s in SCENES for t in FIELDS if a.scene in (None,s) and a.teacher in (None,t)]
    rows=[]
    while tasks:
        for s,t in tasks.copy():
            if a.action=='follow':
                if not (LIVE/s/(t+'.json')).exists():continue
                pack(s,t)
            row=restore(s,t,a.out if a.action=='restore' else None)
            rows.append(row);tasks.remove((s,t))
            print('verified',s,t,row['extra'],row['compressed'],shutil.disk_usage(Z).free)
        if tasks:time.sleep(4)
    if len(rows)==32:dump(Z/'metrics/archives.csv',rows)
