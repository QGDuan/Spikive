"""Lossless storage against the same field's D19. No CUDA is required for decoding."""
from pathlib import Path
import argparse,gc,json,os,re,sys,tempfile
import numpy as np
import zstandard as zstd
import export21
from export21 import SCENES,FIELDS,PATCH_COLS,digest,original
from data15 import job,ply,save,sha
J=Path(__file__).resolve().parent
R=Path(os.environ['R'])
MODES=('FrozenShort','Frozen15','Frozen30')

def paths(s,t,mode):
    assert s in SCENES and t in FIELDS and mode in MODES
    return J/'models'/mode/job(s,t)

def header(h,n):
    return re.sub(b'element vertex [0-9]+',b'element vertex '+str(n).encode(),h)

def record(s,t,mode,h,x,r,y,ix):
    n=len(x)
    assert ix.dtype==np.int32 and len(ix)==len(y)>n
    birth=ix[n:]
    assert np.array_equal(ix[:n],np.arange(n)) and len(np.unique(birth))==len(birth)
    assert birth.min()>=0 and birth.max()<n
    mask=np.ones(110,dtype=bool)
    mask[PATCH_COLS]=False
    assert np.isfinite(y).all() and np.array_equal(y[:,mask].view('u4'),x[:,mask][ix].view('u4'))
    assert np.all(y[n:,54]<y[birth,54])
    untouched=np.ones(n,dtype=bool)
    untouched[birth]=False
    assert np.array_equal(y[:n,54][untouched],x[:,54][untouched])
    assert np.max(np.abs(y[:n,55:57][untouched]-x[:,55:57][untouched]))<=1/64+2e-6
    assert np.max(np.abs(y[:,6:9]-x[:,6:9][ix]))*.28209479177387814<=2/255+1e-6
    return dict(scene=s,teacher=t,arm=mode,n=len(y),d19=digest(h,x),ply_sha=digest(header(h,len(ix)),y),
                u16_index=sha(ix),parent_sha=sha(r[ix]),geometry_sha=sha(y[:,:61]),feature_sha=sha(y[:,61:93]))

def predict(a,b): # y55 and the zero log-determinant relation predict y56.
    return a[:,8]-(b-a[:,7])

def pack(s,t,mode):
    prefix=paths(s,t,mode)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    src=R/'fields'/mode/s/(t+'.ply')
    info=json.loads(src.with_suffix('.json').read_text())
    hh,y=ply(src)
    h,x,r=original(s,t)
    ix=np.load(src.with_suffix('.u16.npy'))
    assert header(h,len(y))==hh and np.array_equal(np.load(src.with_suffix('.parent.npy')),r[ix])
    check=record(s,t,mode,h,x,r,y,ix)
    assert all(info[k]==v for k,v in check.items())
    a=x[:,PATCH_COLS][ix].copy()
    b=y[:,PATCH_COLS].copy()
    a[:,8]=predict(a,b[:,7])
    delta=b.view('<i4')-a.view('<i4')
    # Bijective mod 2^32 deltas, signed zig-zag and byte planes.
    code=((delta<<1)^(delta>>31)).T.copy().view('u1').reshape(-1,len(ix),4).transpose(0,2,1)
    payload=zstd.ZstdCompressor(level=8).compress(ix[len(x):].tobytes()+code.tobytes())
    meta=dict(export=info,payload=sha(payload),uid_count=len(x),splits=len(y)-len(x),bytes=len(payload))
    if prefix.with_suffix('.json').exists():
        assert meta==json.loads(prefix.with_suffix('.json').read_text())
    else:
        prefix.with_suffix('.zst').write_bytes(payload)
        prefix.with_suffix('.json').write_text(json.dumps(meta,indent=1))
    del x,a,b,delta,code
    hh2,out,idx,_,_=load(s,t,mode)
    assert np.array_equal(out.view('u4'),y.view('u4')) and hh2==hh and np.array_equal(ix,idx)
    print(s,t,mode,len(y),len(payload),round(len(payload)/len(y),3),flush=True)

def load(s,t,mode,base=None):
    prefix=paths(s,t,mode)
    meta=json.loads(prefix.with_suffix('.json').read_text())
    info=meta['export']
    packed=prefix.with_suffix('.zst').read_bytes()
    assert sha(packed)==meta['payload']
    h,x,r=base if base is not None else original(s,t)
    m,k=meta['uid_count'],meta['splits']
    assert m==len(x)
    buf=zstd.ZstdDecompressor().decompress(packed)
    ix=np.r_[np.arange(m,dtype='<i4'),np.frombuffer(buf,'<i4',count=k)]
    d=np.frombuffer(buf,'u1',offset=4*k).reshape(len(PATCH_COLS),4,len(ix))
    c=d.transpose(0,2,1).copy().view('<u4')[:,:,0].T
    delta=((c>>1)^(-(c&1))).view('<i4')
    y=x[ix]
    a=y[:,PATCH_COLS].copy()
    vals=(a.view('<i4')+delta).view('<f4')
    vals[:,8]=(predict(a,vals[:,7]).view('<i4')+delta[:,8]).view('<f4')
    y[:,PATCH_COLS]=vals
    check=record(s,t,mode,h,x,r,y,ix)
    assert all(info[k]==v for k,v in check.items())
    return header(h,len(y)),y,ix,r[ix],info

def restore_one(s,t,mode,dest=None,cold=False):
    if cold:
        sys.path.insert(0,str(J.parents[1]/'gsn-v16/code'))
        from archive16 import restore
        sys.path.pop(0)
        old=export21.U16
        with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
            try:
                export21.U16=Path(tmp)/'field'
                restore(s,t,export21.U16)
                h,y,ix,roots,info=load(s,t,mode)
            finally:
                export21.U16=old
    else:
        h,y,ix,roots,info=load(s,t,mode)
    if dest:
        out=dest/mode
        p=out/s/(t+'.ply')
        if any(p.parent.glob(t+'.*')):raise FileExistsError(p)
        p.parent.mkdir(parents=True,exist_ok=True)
        np.save(p.with_suffix('.u16.npy'),ix)
        assert info==save(out,s,t,h,y,roots,{k:info[k] for k in ('u16_index','train','arm','steps','d19')})
    print(s,t,mode,info['ply_sha'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=(*MODES,'all'))
    p.add_argument('--scene',nargs='+',choices=SCENES,default=SCENES)
    p.add_argument('--teacher',nargs='+',choices=FIELDS,default=FIELDS)
    p.add_argument('--pack',action='store_true')
    p.add_argument('--cold',action='store_true')
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    assert not (a.pack and (a.cold or a.dest))
    for mode in MODES if a.mode=='all' else [a.mode]:
        for s in a.scene:
            for t in a.teacher:
                prefix=paths(s,t,mode)
                if mode!='FrozenShort' and (s,t) not in (('scan97','sam1'),('horse','sam1')) and not prefix.with_suffix('.json').exists():continue
                if a.pack:pack(s,t,mode)
                else:restore_one(s,t,mode,a.dest,a.cold)
                gc.collect()
