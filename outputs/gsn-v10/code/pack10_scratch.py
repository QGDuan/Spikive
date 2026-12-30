"""Reversible packing for the obsolete RBF intermediate checkpoints. Keep both final PLYs in each run."""
import json,hashlib,os,sys,struct,re
from pathlib import Path
import numpy as np,zstandard as zstd
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parents[1]/'work/interactive/rbf/long'
def sha(buf):return hashlib.sha256(buf).hexdigest()
def decode(f):
    with f.open('rb')as h:
        ln,=struct.unpack('<I',h.read(4));m=json.loads(h.read(ln));buf=h.read()
    a=zstd.ZstdDecompressor().decompress(buf[:m['cut']])
    x=zstd.ZstdDecompressor().decompress(buf[m['cut']:])
    b=np.bitwise_xor(np.frombuffer(a,'u1'),np.frombuffer(x,'u1')).tobytes()
    assert sha(a)==m['rgb'] and sha(b)==m['semantic']
    return (a,b)
def action(mode):
    live=set()
    for d in Path('/proc').glob('[0-9]*/fd'):
        for f in d.glob('*'):
            try:live.add(os.readlink(f))
            except OSError:pass
    for folder in sorted(BASE.glob('*/*/gs_model')):
        if folder.resolve()!=folder or not folder.is_relative_to(BASE):continue
        pairs=sorted((int(f.stem[12:]),f)for f in folder.glob('gs_semantic_*.ply')if re.fullmatch(r'gs_semantic_\d+\.ply',f.name))
        if not pairs:continue
        last=pairs[-1][0]
        assert (folder/f'gs_{last}.ply').is_file()
        if mode=='pack':
            for i,p in pairs[:-1]:
                q=folder/f'gs_{i}.ply'
                f=folder/f'pair_{i}.zst'
                if not q.is_file()or f.exists():continue
                for path in (q,p):assert path.resolve()==path and path.stat().st_nlink==1 and str(path) not in live
                a=q.read_bytes();b=p.read_bytes()
                if len(a)!=len(b)or not a.startswith(b'ply\n') or not b.startswith(b'ply\n'):continue
                comp=zstd.ZstdCompressor(level=2,write_checksum=True)
                diff=np.bitwise_xor(np.frombuffer(a,'u1'),np.frombuffer(b,'u1'))
                x=comp.compress(a);y=comp.compress(diff)
                info=dict(folder=str(folder.relative_to(BASE)),step=i,last=last,rgb=sha(a),semantic=sha(b),cut=len(x),old=2*len(a),new=len(x)+len(y))
                h=json.dumps(info).encode()
                with f.open('xb')as dest:
                    dest.write(struct.pack('<I',len(h))+h+x+y);dest.flush();os.fsync(dest.fileno())
                assert decode(f)==(a,b)and q.read_bytes()==a and p.read_bytes()==b
                with (ROOT/'metrics/intermediate10.jsonl').open('a')as out:out.write(json.dumps(info)+'\n')
                q.unlink();p.unlink()
                print(folder.relative_to(BASE),i,len(a)*2-f.stat().st_size,flush=True)
        else:
            for f in sorted(folder.glob('pair_*.zst')):
                i=int(f.stem[5:]);x,y=decode(f)
                if mode=='restore':
                    for p,data in [(folder/f'gs_{i}.ply',x),(folder/f'gs_semantic_{i}.ply',y)]:
                        if p.exists():assert p.read_bytes()==data
                        else:
                            with p.open('xb')as out:out.write(data)
                        assert p.read_bytes()==data
if __name__=='__main__':
    assert sys.argv[1]in ('verify','pack','restore')
    action(sys.argv[1])
