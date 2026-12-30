"""Lossless FHGS checkpoints on the original 110-column PLY, identical row IDs.
Usage: python code/r10_pack.py export garden safe_sam2 /tmp/garden-sam2.ply
       python code/r10_pack.py verify
Use safe_rgb for the matched RGB control. Unprefixed branches are proposals
before applying the cross-fitted reliability.
"""
import sys,numpy as np,json,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import zstandard as zstd
ROOT=Path(__file__).resolve().parents[1]
V9=ROOT.parent/'gsn-v9'
sys.path.insert(0,str(ROOT.parent/'gsn-split/code'))
import export8 as base
STORE=ROOT/'render/models'
SCENES=base.SCENES
ARMS=base.ARMS
SMALL=tuple([*range(3),*range(54,61),*range(6,9)])
LARGE=SMALL+tuple(range(9,54))
def field(sc,key,n):
    if key=='rgb':raise ValueError('RGB uses its frozen archival columns')
    table=base.read_csv(V9/'metrics/render9_fields.csv')
    row=next(v for v in table if (v['scene'],v['teacher'])==(sc,key))
    data=(V9/f'render/models/fields/{sc}_{key}.zst').read_bytes()
    base.check(base.sha(data)==row['sha'],'frozen field source')
    f=base.unshuffle(zstd.ZstdDecompressor().decompress(data,max_output_size=128*n),n,32)
    base.check(base.sha(f)==row['bank'],'frozen field hash')
    return f
def encode(x,y):
    d=y.view('<u4')-x.view('<u4')
    packed=(d<<1)^(d.view('<i4')>>31).view('<u4')
    return zstd.ZstdCompressor(level=5,write_checksum=True).compress(base.transpose_bytes(packed))
def decode(x,data):
    n,w=x.shape
    raw=zstd.ZstdDecompressor().decompress(data,max_output_size=n*w*4)
    z=base.unshuffle(raw,n,w).view('<u4')
    d=(z>>1)^(np.zeros_like(z)-(z&1))
    return (x.view('<u4')+d).view('<f4')
def pack(sc,key,h,x,start,meta):
    folder=STORE/sc;folder.mkdir(exist_ok=True,parents=True)
    cols=LARGE if key=='warm'else SMALL
    data=encode(start[:,cols],x[:,cols])
    base.check(base.sha(x[:,cols])==base.sha(decode(start[:,cols],data)),'not lossless')
    base.write_file(folder/(key+'.zst'),data)
    record=dict(scene=sc,method=key,n=len(x),parent='v8_rgb'if key=='warm'else'warm',parent_sha=base.file_digest(h,start),
        ply_sha=base.file_digest(h,x),zstd_sha=base.sha(data),bytes=len(data),feature_sha=base.sha(x[:,61:93]),fields=base.hashes(h,x),**meta)
    base.write_file(folder/(key+'.json'),json.dumps(record,ensure_ascii=False,sort_keys=True,indent=2).encode())
    return record
def corrected(sc,h,x,anchor=None):
    folder=STORE/sc
    rec=json.loads((folder/'reliability.json').read_text())
    z=np.load(folder/'reliability.npy',allow_pickle=False)
    if anchor is None:anchor=base.restore(sc,'rgb')[1]
    base.check(rec['scene']==sc and rec['base']==base.file_digest(h,anchor),'wrong anchor')
    base.check(rec['sha']==base.sha(z)and len(z)==len(x),'reliability field')
    out=x.copy()
    # Center, two log-scales, rotation (renderer normalizes), logit opacity,
    # and degree 0..3 spherical harmonics. No changes to teacher or point IDs.
    for start,end in [(0,3),(6,61)]:
        out[:,start:end]=anchor[:,start:end]+z[:,None]*(x[:,start:end]-anchor[:,start:end])
    base.check(np.array_equal(out[:,61:],x[:,61:]),'feature changed')
    return out
def restore(sc,method='rgb'):
    safe=method.startswith('safe_')
    if safe:method=method[5:]
    base.check(sc in SCENES and method in (*ARMS,'warm'),'unknown scene/method')
    h,x=base.restore(sc,'rgb')
    anchor=x.copy()if safe else None
    for key in ['warm']+([]if method=='warm'else [method]):
        folder=STORE/sc
        rec=json.loads((folder/(key+'.json')).read_text())
        base.check(rec['method']==key and rec['scene']==sc and rec['parent_sha']==base.file_digest(h,x),'wrong parent')
        data=(folder/(key+'.zst')).read_bytes()
        base.check(rec['zstd_sha']==base.sha(data),'delta checksum')
        cols=LARGE if key=='warm'else SMALL
        x[:,cols]=decode(x[:,cols],data)
        if key not in ('warm','rgb'):x[:,61:93]=field(sc,key,len(x))
        base.check(base.sha(x[:,61:93])==rec['feature_sha'],'ordered feature hash')
        base.check(base.file_digest(h,x)==rec['ply_sha'],'ordered PLY hash')
        base.check(base.hashes(h,x)==rec['fields'],'property hash')
    if safe:
        x=corrected(sc,h,x,anchor)
        manifest=ROOT/'metrics/r10_release.csv'
        if manifest.exists():
            rows=[r for r in base.read_csv(manifest) if (r['scene'],r['method'])==(sc,'safe_'+method)]
            base.check(len(rows)==1 and rows[0]['ply_sha']==base.file_digest(h,x),'final PLY mismatch')
            base.check(rows[0]['feature_sha']==base.sha(x[:,61:93]),'final frozen field mismatch')
    return h,x
def verify(pair):
    sc,key=pair
    h,x=restore(sc,key)
    return dict(scene=sc,method=key,n=len(x),bytes=len(h)+x.nbytes,ply_sha=base.file_digest(h,x),feature_sha=base.sha(x[:,61:93]))
def export(sc,key,dest):
    h,x=restore(sc,key)
    with Path(dest).open('xb')as f:
        f.write(h);x.tofile(f)
    sha=base.file_digest(h,x)
    base.check(base.sha(Path(dest).read_bytes())==sha,'failed readback')
    return sha
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['export','verify'])
    p.add_argument('args',nargs='*')
    a=p.parse_args()
    if a.cmd=='export':print(export(*a.args))
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(verify,[(sc,t)for sc in SCENES for t in ('warm',*ARMS,*('safe_'+k for k in ARMS))]))
        base.write_csv(ROOT/'metrics/r10_verify.csv',rows)
        print('verified',len(rows))
