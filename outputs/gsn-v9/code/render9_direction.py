"""Optional, lossless geometry for the angular-loss-only ablation.
Apply signed, reversible deltas of float32 bit patterns to the trust bank.
This companion never changes the archived production model.
"""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import zstandard
from render9_pack import ROOT,STORE,TMP,base,restore as primary
STAGE=TMP/'angular'
DEST=STORE/'angular'
def encode(old,new):
    d=new.view('<u4')-old.view('<u4')
    zigzag=(d<<1)^(d.view('<i4')>>31).view('<u4')
    return zstandard.ZstdCompressor(level=9,write_checksum=True).compress(base.transpose_bytes(zigzag))
def decode(old,blob):
    n,k=old.shape
    raw=zstandard.ZstdDecompressor().decompress(blob,max_output_size=n*k*4)
    z=base.unshuffle(raw,n,k).view('<u4')
    delta=(z>>1)^(np.zeros_like(z)-(z&1))
    return (old.view('<u4')+delta).view('<f4')
def process(pair):
    sc,teacher=pair
    h,x,meta=primary(sc,'trust_'+teacher)
    with np.load(TMP/f'results/direction_{teacher}/{sc}.npz')as src:
        y=np.column_stack([src[k].reshape(len(x),-1)for k,_,_ in base.DYNAMIC]).astype('<f4',copy=False)
    old=x[:,base.COLS]
    ref=base.read_csv(ROOT/f'render/{sc}/direction_{teacher}.csv')[0]
    base.check(ref['feature_sha']==meta['feature_sha256'],'unexpected teacher')
    blob=encode(old,y)
    x[:,base.COLS]=decode(old,blob)
    base.check(base.sha(x[:,base.COLS])==base.sha(y),'dynamic bits changed')
    base.write_file(STAGE/f'{sc}_{teacher}.zst',blob)
    return dict(scene=sc,teacher=teacher,n=len(x),base=meta['ply_sha256'],feature=meta['feature_sha256'],
                bytes=len(blob),blob=base.sha(blob),dynamic=base.sha(y),sha=base.file_digest(h,x))
def restore(sc,teacher):
    key=sc+'_'+teacher
    table=base.read_csv(ROOT/'metrics/render9_direction.csv')
    r=next(row for row in table if (row['scene'],row['teacher'])==(sc,teacher))
    h,x,meta=primary(sc,'trust_'+teacher)
    base.check(meta['ply_sha256']==r['base']and meta['feature_sha256']==r['feature'],'wrong parent')
    blob=(DEST/(key+'.zst')).read_bytes()
    base.check(base.sha(blob)==r['blob'],'bad delta')
    x[:,base.COLS]=decode(x[:,base.COLS],blob)
    base.check(base.sha(x[:,base.COLS])==r['dynamic']and base.file_digest(h,x)==r['sha'],'bad model')
    return h,x,r
def verify(pair):
    h,x,r=restore(*pair)
    return r['sha']
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['pack','verify','export'])
    p.add_argument('args',nargs='*')
    a=p.parse_args()
    cases=[(sc,k)for sc in base.SCENES for k in base.ARMS[1:]]
    if a.cmd=='pack':
        STAGE.mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=2)as pool:rows=list(pool.map(process,cases))
        total=sum(r['bytes']for r in rows)
        print('portable',len(rows),total/2**20,'MiB',flush=True)
        DEST.mkdir(exist_ok=True)
        for r in rows:
            name=r['scene']+'_'+r['teacher']+'.zst'
            base.write_file(DEST/name,(STAGE/name).read_bytes())
        base.write_csv(ROOT/'metrics/render9_direction.csv',rows)
    elif a.cmd=='export':
        sc,k,out=a.args
        h,x,r=restore(sc,k)
        with Path(out).open('xb')as f:f.write(h);x.tofile(f)
        base.check(base.sha(Path(out).read_bytes())==r['sha'],'file checksum')
        print(out,r['sha'])
    else:
        with ProcessPoolExecutor(max_workers=2)as pool:rows=list(pool.map(verify,cases))
        print('verified',len(rows))
