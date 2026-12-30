"""Replay split/merge and exact frozen-feature ownership. No CUDA required.

Run after source env.sh. export('scan97','sam1','/path/to/empty/output').
Inputs are same-model U16 and archived RGB-only corrections through D19.
"""
from pathlib import Path
from data15 import save,sha,ply,job,SCENES,FIELDS
import numpy as np
import hashlib,io,json,re,sys,zstandard as zstd
import pack18

J=Path(__file__).resolve().parent
U16=Path('/dev/shm/gsn18/ply')
RGB=J.parents[1]/'gsn-v19/rgb/models'
ARMS=('Pruned21','Identity21','Support21')
PATCH_COLS=[0,1,2,6,7,8,54,55,56] # position, DC, logit, tangent log scales

def digest(h,x):
    a=hashlib.sha256(h)
    a.update(x)
    return a.hexdigest()

def original(s,t):
    assert s in SCENES and t in FIELDS
    p=U16/s/(t+'.ply')
    h,x=ply(p)
    roots=np.load(p.with_suffix('.parent.npy'))
    u=json.loads(p.with_suffix('.json').read_text())
    assert digest(h,x)==u['ply_sha'] and sha(roots)==u['parent_sha']
    y0,d,prior=pack18.read_model(s,t,h,x)
    y=pack18.apply_delta(d,y0,'R18')
    del d,y0
    f=RGB/(job(s,t)+'_dc')
    b=f.with_suffix('.zst').read_bytes()
    info=json.loads(f.with_suffix('.json').read_text())
    assert info['scene']==s and info['teacher']==t and info['payload_sha']==sha(b)
    assert digest(h,y)==prior['results']['R18']['ply_sha']==info['base_sha']
    assert info['feature_sha']==sha(y[:,61:93])
    z=zstd.ZstdDecompressor().decompress(b)
    delta=np.frombuffer(z,'u1').reshape(2,3,2,len(y))[0].transpose(2,0,1).copy().view('<f2')[:,:,0]
    y[:,6:9]+=.5*delta.astype('<f4')
    assert digest(h,y)==info['results']['D19']['ply_sha']
    return h,y,roots

def cases(s,t,h,x,roots,proposal):
    n=len(x)
    ids=proposal['ids']
    assert ids.dtype==np.dtype('int32') and len(np.unique(ids))==len(ids) and ids.min()>=0 and ids.max()<n
    k=len(ids)
    uid=np.r_[np.arange(n,dtype='<i4'),ids]
    post=x[uid]
    changed=np.r_[ids,np.arange(n,n+k)]
    post[np.ix_(changed,PATCH_COLS)]=proposal['new']
    remove=np.unpackbits(proposal['remove'],count=n+k).astype(bool)
    # Independent replay of minimal UID protection. Primary is always the stronger component.
    assert (post[ids,54]>post[n:,54]).all()
    assert np.array_equal(np.packbits(remove[:n]),proposal['protect'])
    assert np.max(post[remove,54],initial=-np.inf)<np.log(.05/.95)+2e-6
    assert np.min(post[~remove,54],initial=np.inf)>=np.log(.05/.95)-2e-6
    for arm in ARMS:
        mask=remove.copy()
        if arm!='Pruned21':
            mask[:n]=False
        if arm=='Support21':
            # An incomplete pair is retracted to the exact original, not to a shifted survivor.
            retract=ids[remove[n:]]
            post[retract]=x[retract]
        ix=uid[~mask]
        y=post[~mask]
        head=re.sub(b'element vertex [0-9]+',b'element vertex '+str(len(ix)).encode(),h)
        assert np.array_equal(y[:,61:].view('<u4'),x[ix,61:].view('<u4'))
        if arm!='Pruned21':
            assert np.array_equal(ix[:n],np.arange(n))
        rec=dict(ply_sha=digest(head,y),feature_sha=sha(y[:,61:93]),u16_index=sha(ix),
                 parent_sha=sha(roots[ix]),n=len(ix),live_uids=int((~mask[:n]).sum()))
        yield arm,head,y,ix,rec

def export(s,t,dest):
    assert s in SCENES and t in FIELDS
    f=J/'models'/job(s,t)
    info=json.loads(f.with_suffix('.json').read_text())
    assert (s,t)==(info['scene'],info['teacher'])
    payload=f.with_suffix('.npz').read_bytes()
    assert sha(payload)==info['payload_sha']
    h,x,roots=original(s,t)
    assert info['base']==digest(h,x)
    rows={}
    with np.load(io.BytesIO(payload),allow_pickle=False) as proposal:
        for arm,head,y,ix,rec in cases(s,t,h,x,roots,proposal):
            assert rec==info['results'][arm]
            out=Path(dest)/arm
            p=out/s/(t+'.ply')
            if any(p.parent.glob(t+'.*')):
                raise FileExistsError(p)
            rows[arm]=save(out,s,t,head,y,roots[ix],dict(arm=arm,u16_index=sha(ix)))
            np.save(p.with_suffix('.u16.npy'),ix)
            assert all(rows[arm][k]==rec[k] for k in ['ply_sha','feature_sha','parent_sha','u16_index','n'])
    return rows

if __name__=='__main__':
    if len(sys.argv)!=4:
        raise SystemExit('usage: export21.py SCENE TEACHER DEST')
    print(json.dumps(export(*sys.argv[1:]),indent=1))
