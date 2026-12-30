"""Exact owner-checked reconstruction, including the previous Native30 ablation."""
from pathlib import Path
import os,json,sys,argparse,base64
import numpy as np
import zstandard as zstd
from data15 import ply,sha,save
from export21 import J,U16,digest

S,T='scan97','sam1'
TAG=f'{S}_{T}'
OLD=J.parents[1]/'gsn-v20/fhgs/native'
NEW=J/'native'
R=Path(os.environ['R'])
SOURCES=dict(Protected15=R/'native/k15000',Protected30=R/'native/ply',Projected30=R/'projection')
def raw(arm):
    assert arm in SOURCES
    path=SOURCES[arm]/S/(T+'.ply')
    h,x=ply(path)
    a=json.loads(path.with_suffix('.json').read_text())
    ix=np.load(path.with_suffix('.u16.npy' if arm=='Projected30' else '.parent.npy'))
    assert a['scene']==S and a['teacher']==T and a['ply_sha']==digest(h,x)
    assert sha(ix)==a['u16_index' if arm=='Projected30' else 'parent_sha']
    return h,x,ix

def original():
    f=U16/S/(T+'.ply')
    h,x=ply(f)
    b=json.loads(f.with_suffix('.json').read_text())
    ids=np.load(f.with_suffix('.parent.npy'))
    assert digest(h,x)==b['ply_sha'] and sha(ids)==b['parent_sha']
    return x,ids,b['ply_sha']

def record(arm,h,x,ix,b,roots):
    assert ix.shape==(len(x),) and ix.dtype==np.int32 and ix.max()<len(b) and ix.min()>=0
    assert np.array_equal(x[:,61:].view('u4'),b[ix,61:].view('u4'))
    assert np.array_equal(x[:,3:6].view('u4'),b[ix,3:6].view('u4'))
    if arm!='Native30':
        assert np.array_equal(np.unique(ix),np.arange(len(b)))
    return dict(scene=S,teacher=T,variant=arm,n=len(x),ply_sha=digest(h,x),
          feature_sha=sha(x[:,61:93]),u16_ids=sha(ix),root_ids=sha(roots[ix]),
          root_count=len(np.unique(roots[ix])))

def pack(arm):
    out=NEW/arm
    out.mkdir(exist_ok=True)
    base,roots,src=original()
    h,x,ix=raw(arm)
    info=record(arm,h,x,ix,base,roots)
    cols=np.r_[0:3,6:61]
    planar=np.ascontiguousarray(x[:,cols].T).view('u1').reshape(len(cols),len(x),4)
    packed=zstd.ZstdCompressor(level=7).compress(ix.tobytes()+planar.transpose(0,2,1).tobytes())
    meta=dict(sha=sha(packed),cols=cols.tolist(),header=base64.b64encode(h).decode(),source=src,
              live_uids=len(np.unique(ix)),**info)
    if (out/'archive.json').exists():
        assert meta==json.loads((out/'archive.json').read_text())
    else:
        (out/(TAG+'.zst')).write_bytes(packed)
        (out/'archive.json').write_text(json.dumps(meta,indent=1))
    del packed,planar
    header,y,mapping=load(arm)
    assert h==header and np.array_equal(ix,mapping)
    assert np.array_equal(x.view('<u4'),y.view('<u4'))
    print('Verified',arm,len(x),'rows',info['ply_sha'],flush=True)

def load(arm):
    assert arm in (*SOURCES,'Native30')
    folder=OLD if arm=='Native30' else NEW/arm
    info=json.loads((folder/'archive.json').read_text())
    b,roots,stamp=original()
    if arm!='Native30':
        assert info['source']==stamp
    payload=(folder/(TAG+'.zst')).read_bytes()
    assert sha(payload)==info['sha']
    buf=zstd.ZstdDecompressor().decompress(payload)
    n=info['n']
    ix=np.frombuffer(buf,'<i4',count=n)
    cols=info['cols']
    data=np.frombuffer(buf,dtype='u1',offset=4*n).reshape(len(cols),4,n)
    x=b[ix]
    x[:,cols]=data.transpose(0,2,1).copy().view('<f4')[:,:,0].T
    h=base64.b64decode(info['header'])
    ref=record(arm,h,x,ix,b,roots)
    assert all(info[k]==v for k,v in ref.items())
    return h,x,ix

def export(arm,dest):
    dest=Path(dest)
    if any((dest/S).glob(T+'.*')):
        raise FileExistsError(dest/S/T)
    h,x,ix=load(arm)
    _,roots,_=original()
    info=save(dest,S,T,h,x,roots[ix],dict(arm=arm,u16_index=sha(ix)))
    np.save(dest/S/(T+'.u16.npy'),ix)
    assert info['ply_sha']==digest(h,x)
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=(*SOURCES,'Native30'))
    group=p.add_mutually_exclusive_group()
    group.add_argument('--pack',action='store_true')
    group.add_argument('--export',type=Path)
    a=p.parse_args()
    if a.pack:
        pack(a.arm)
    elif a.export:
        print(export(a.arm,a.export))
    else:
        h,x,ix=load(a.arm)
        print(a.arm,len(x),len(np.unique(ix)),digest(h,x))
