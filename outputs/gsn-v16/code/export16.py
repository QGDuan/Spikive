"""Restore a lossless, verified V16 PLY or its appearance-only refinement."""
from archive16 import *
import tempfile
def export(sc,t,arm,out):
    key=job(sc,t);info=meta(Z/'archive'/key);m=info['meta']
    out=Path(out).expanduser().resolve();out.mkdir(exist_ok=True,parents=True)
    dest=out/f'{key}_{arm}.ply'
    if any(dest.with_suffix(ext).exists()for ext in ['.json','.parent.npy','.ply']):raise FileExistsError(dest)
    if shutil.disk_usage(out).free<m['bytes']+20_000_000:raise OSError('Need more space for the full-precision field')
    with tempfile.TemporaryDirectory(dir=R/'tmp')as tmp:
        root=Path(tmp);restore(sc,t,root)
        src=root/f'{sc}/{t}.ply';h,x=ply(src)
        if arm=='U16':
            blob=src
        else:
            path=Z/('joint' if arm=='Joint16'else 'dc')/'models'/key
            rec=meta(path);b=zstd.ZstdDecompressor().decompress(path.with_suffix('.zst').read_bytes())
            assert rec['source']==m['ply_sha']
            z=np.frombuffer(b,dtype='u1').reshape(3,4,len(x)).transpose(2,0,1).copy().view('<u4')[:,:,0]
            y=np.array(x);y.view('<u4')[:,6:9]+=z
            assert sha(y[:,6:9])==rec['dc_sha']and sha(y[:,61:93])==m['feature_sha']
            blob=root/'reconstruction.ply'
            with blob.open('wb')as f:f.write(h);y.tofile(f)
            m.update(ply_sha=rec['ply_sha'],geometry_sha=sha(y[:,:61]),reference_appearance=rec['source'])
        assert digest(blob)==m['ply_sha']
        m.update(arm=arm,path=dest.name)
        with dest.open('xb')as f,blob.open('rb')as source:shutil.copyfileobj(source,f)
        assert digest(dest)==m['ply_sha']
        np.save(dest.with_suffix('.parent.npy'),np.load(src.with_suffix('.parent.npy')))
        dest.with_suffix('.json').write_text(json.dumps(m,indent=1))
    return dest,m
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scene',choices=SCENES);cli.add_argument('teacher',choices=FIELDS)
    cli.add_argument('--appearance',choices=['U16','DC16','Joint16'],default='U16')
    cli.add_argument('--out',type=Path,default=Z/'exported')
    a=cli.parse_args();p,m=export(a.scene,a.teacher,a.appearance,a.out)
    print(p,m['n'],m['ply_sha'])
