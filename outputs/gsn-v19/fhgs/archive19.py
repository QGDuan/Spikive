"""Reversible opacity deltas for five arms on the sealed 32 R18 PLYs."""
import hashlib,os,sys,argparse,json
from pathlib import Path
import numpy as np
import zstandard as zstd
D=Path(__file__).resolve().parent
ARMS={'rgb':None,'native':'rgb','paper':'rgb','conditional':'native','vector2':'rgb'}
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else np.ascontiguousarray(x)).hexdigest()
def get_meta(tag):
    f=D/f'metrics/{tag}.json'
    assert sha(f.read_bytes())==json.loads((D/'lock.json').read_text())['run'][tag][0]
    return json.loads(f.read_text())
def initial(meta,root):
    p=Path(root)/meta['scene']/(meta['teacher']+'.ply')
    cfg=json.loads(p.with_suffix('.json').read_text())
    x=np.memmap(p,'<f4','r',offset=cfg['header'],shape=(cfg['n'],110))
    assert sha(x[:,54])==meta['initial'] and sha(x[:,61:93])==meta['feature']
    return x[:,54].view('<u4')
def pack(tag,meta,root):
    y={None:initial(meta,root)}
    r=Path(os.environ['R'])/f'model/{tag}.npz'
    with np.load(r)as state:
        for k in ARMS:
            assert sha(state[k])==meta['final'][k]
            y[k]=state[k][:,0].view('<u4')
    b=np.stack([(y[k]-y[ref]).view('u1').reshape(-1,4).T for k,ref in ARMS.items()])
    return zstd.ZstdCompressor(level=8).compress(b.tobytes())
def unpack(blob,meta,root):
    y={None:initial(meta,root)}
    a=zstd.ZstdDecompressor().decompress(blob)
    z=np.frombuffer(a,'u1').reshape(len(ARMS),4,-1).transpose(0,2,1).copy().view('<u4')[:,:,0]
    for src,(k,ref) in zip(z,ARMS.items()):
        y[k]=y[ref]+src
        assert sha(y[k])==meta['final'][k],(meta['scene'],meta['teacher'],k)
    return {k:y[k].view('<f4')[:,None]for k in ARMS}
def load(tag,root):
    meta=get_meta(tag)
    data=(D/f'deltas/{tag}.zst').read_bytes()
    assert sha(data)==json.loads((D/'deltas.json').read_text())['sha'][tag]
    return unpack(data,meta,root)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    p.add_argument('--root',type=Path,default=Path('/dev/shm/gsn18/ply'))
    p.add_argument('--export',nargs=3,metavar=('TAG','ARM','OUTPUT_PLY'))
    args=p.parse_args()
    if args.export:
        tag,arm,dest=args.export
        vals=load(tag,args.root)
        assert arm in ARMS
        from data15 import ply
        import pack18
        meta=get_meta(tag)
        sc=meta['scene'];t=meta['teacher']
        h,x=ply(args.root/sc/(t+'.ply'))
        y,r,info=pack18.read_model(sc,t,h,x)
        y=pack18.apply_delta(r,y,'R18')
        assert pack18.digest(h,y)==meta['r18']
        y[:,54]=vals[arm][:,0]
        with Path(dest).open('xb') as f:
            f.write(h)
            y.tofile(f)
        print(tag,arm,len(y),pack18.digest(h,y))
        return
    manifest=json.loads((D/'lock.json').read_text())
    out=D/'deltas'
    if args.save:out.mkdir()
    hashes={}
    for tag in manifest['run']:
        meta=get_meta(tag)
        path=out/(tag+'.zst')
        if args.save:
            payload=pack(tag,meta,args.root)
            unpack(payload,meta,args.root)
            path.write_bytes(payload)
        hashes[tag]=sha(path.read_bytes())
    if args.save:
        (D/'deltas.json').write_text(json.dumps(dict(arms=ARMS,sha=hashes),indent=2))
    n=sum(len(load(t,args.root))for t in hashes)
    print('Reconstructed and SHA-verified',n,'opacity fields, bytes',sum(f.stat().st_size for f in out.glob('*.zst')))
    assert n==160
if __name__=='__main__':main()
