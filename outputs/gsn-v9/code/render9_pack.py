"""Lossless V9 renderer checkpoints relative to V8 RGB PLY (never V8 teacher geometry).
No access to teacher checkpoints, images, or CUDA required for export.
"""
import argparse,hashlib,json,os,sys,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import zstandard
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'gsn-split/code'))
import export8 as base
STORE=ROOT/'render/models'
TMP=Path('/dev/shm/gsn9/render')
def pack(pair):
    sc,m=pair
    arm,teacher=m.split('_')
    v=base.read_csv(ROOT/f'render/{sc}/{m}.csv')[0]
    h,x=base.restore(sc,'rgb')
    initial=base.file_digest(h,x)
    n=len(x)
    z=np.load(TMP/f'results/{m}/{sc}.npz')
    out=STORE/sc;out.mkdir(exist_ok=True,parents=True)
    cols=np.column_stack([z[k].reshape(n,-1)for k,_,_ in base.DYNAMIC]).astype('<f4',copy=False)
    old=x[:,base.COLS]
    delta=np.bitwise_xor(old.view('<u4'),cols.view('<u4')).view('<f4')
    x[:,base.COLS]=cols
    data=base.encoded(delta)
    base.write_file(out/f'{m}.zst',data)
    if teacher!='rgb':
        field=np.load(TMP/f'local/{sc}_{teacher}.npy')
        base.check(field.shape==(n,32) and field.dtype==np.dtype('<f4'),'wrong local field')
        x[:,61:93]=field
    base.check(base.sha(x[:,61:93])==v['feature_sha'],'training field changed')
    meta=dict(scene=sc,arm=m,base=initial,n=n,zstd=base.sha(data),seed_order=v['seed_order'],steps=v['steps'],
        feature_sha256=v['feature_sha'],ply_sha256=base.file_digest(h,x),fields=base.hashes(h,x))
    base.write_file(out/f'{m}.json',json.dumps(meta,sort_keys=True,indent=2).encode())
    print('packed',sc,m,len(data),flush=True)
    return dict(scene=sc,model=m,n=n,delta_bytes=len(data),ply_sha=meta['ply_sha256'],feature_sha=v['feature_sha'])
def fieldkey(sc,teacher):return f'{sc}_{teacher}.zst'
def packfield(pair):
    sc,teacher=pair
    source=TMP/f'local/{sc}_{teacher}.npy'
    f=np.load(source)
    proof=next(v for v in base.read_csv(ROOT/'metrics/render9_local.csv')if (v['scene'],v['teacher'])==pair)
    base.check(base.sha(f)==proof['sha'],'unmatched field')
    data=zstandard.ZstdCompressor(level=5,write_checksum=True).compress(base.transpose_bytes(f))
    raw=zstandard.ZstdDecompressor().decompress(data,max_output_size=len(f)*128)
    base.check(base.sha(base.unshuffle(raw,len(f),32))==proof['sha'],'recovered field')
    folder=TMP/'fields';folder.mkdir(exist_ok=True,parents=True)
    base.write_file(folder/fieldkey(*pair),data)
    return dict(scene=sc,teacher=teacher,bytes=len(data),sha=base.sha(data),bank=proof['sha'])
def restore(sc,m):
    arm,teacher=m.split('_')
    base.check(sc in base.SCENES and teacher in base.ARMS and arm=='trust','unsupported model')
    folder=STORE/sc
    meta=json.loads((folder/f'{m}.json').read_text())
    h,x=base.restore(sc,'rgb')
    n=len(x)
    base.check((meta['scene'],meta['arm'],meta['base'],meta['n'])==(sc,m,base.file_digest(h,x),n),'wrong base model')
    data=(folder/f'{m}.zst').read_bytes()
    base.check(base.sha(data)==meta['zstd'],'compressed checksum')
    dec=zstandard.ZstdDecompressor()
    delta=base.unshuffle(dec.decompress(data,max_output_size=n*48),n,12)
    x[:,base.COLS]=np.bitwise_xor(x[:,base.COLS].view('<u4'),delta.view('<u4')).view('<f4')
    if teacher!='rgb':
        src=STORE/'fields'/fieldkey(sc,teacher)
        b=dec.decompress(src.read_bytes(),max_output_size=n*128)
        x[:,61:93]=base.unshuffle(b,n,32)
    base.check(base.sha(x[:,61:93])==meta['feature_sha256'],'frozen feature checksum')
    base.check(base.file_digest(h,x)==meta['ply_sha256'],'PLY checksum')
    base.check(base.hashes(h,x)==meta['fields'],'per-column checksum')
    return h,x,meta
def unpack_fields():
    dest=TMP/'local';dest.mkdir(exist_ok=True,parents=True)
    proof=base.read_csv(ROOT/'metrics/render9_local.csv')
    assert len(proof)==32
    for row in proof:
        sc,teacher,n=row['scene'],row['teacher'],int(row['n'])
        source=STORE/'fields'/fieldkey(sc,teacher)
        data=zstandard.ZstdDecompressor().decompress(source.read_bytes(),max_output_size=n*128)
        f=base.unshuffle(data,n,32)
        base.check(base.sha(f)==row['sha'],'frozen source verification failed')
        path=dest/f'{sc}_{teacher}.npy'
        if path.exists():base.check(base.sha(np.load(path))==row['sha'],'existing temporary field mismatch')
        else:np.save(path,f)
    print('restored',len(proof),'fields')
def verify(pair):
    sc,m=pair
    h,x,r=restore(sc,m)
    return dict(scene=sc,model=m,points=len(x),bytes=len(h)+x.nbytes,sha=base.file_digest(h,x),verified=1)
def export(sc,name,out):
    h,x,r=restore(sc,name)
    with Path(out).open('xb')as f:
        f.write(h)
        x.tofile(f)
    base.readback(Path(out),h,r)
    print(out,r['ply_sha256'])
    return r['ply_sha256']
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['pack','verify','export','fields','unpack-fields'])
    p.add_argument('items',nargs='*')
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.cmd=='export':export(*a.items)
    elif a.cmd=='unpack-fields':unpack_fields()
    else:
        fields=a.cmd=='fields'
        cases=[(sc,k if fields else f'trust_{k}')for sc in base.SCENES for k in base.ARMS if k!='rgb'or not fields]
        with ProcessPoolExecutor(max_workers=a.workers)as pool:rows=list(pool.map(dict(pack=pack,verify=verify,fields=packfield)[a.cmd],cases))
        base.write_csv(ROOT/f'metrics/render9_{a.cmd}.csv',rows)
        print(len(rows),a.cmd,sum(r.get('delta_bytes',r.get('bytes'))for r in rows)/2**20,'MiB')
