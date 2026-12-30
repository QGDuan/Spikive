"""Load frozen, paired 3D Gaussian observations. No masks, prompts or labels."""
from pathlib import Path
import numpy as np,json,hashlib,os,sys,struct,zlib,csv
from functools import lru_cache
R=Path(__file__).resolve().parents[1]
V=R.parent/'gsn-v10'
P=R.parent/'gsn-v9/models/general9/local'
M=R/'models/sem'
LOG=R/'metrics'
T=Path('/dev/shm/gsn11/semantic')
for d in [M,LOG,T]:d.mkdir(exist_ok=True,parents=True)
SC='scan97 scan24 truck garden horse room lounge bonsai'.split()
TE='sam1 sam2 dinov3'.split()
def group(sc):return 'room_lounge' if sc in ('room','lounge') else sc
def train(sc):return [c for c in SC if group(c)!=group(sc)]
def sha(a):return hashlib.sha256(a if isinstance(a,bytes)else np.ascontiguousarray(a)).hexdigest()
def read(p):return json.loads(p.read_bytes())
def table(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def csvout(name,rows):
    with open(LOG/('s11_'+name+'.csv'),'w',encoding='utf-8-sig',newline='')as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-18)
def source(s,t):
    m=read(V/f'ply/{s}/{t}.json');assert m['scene']==s and m['teacher']==t
    return m
def origin(s,t):
    m=source(s,t);p=V/'ply'/m['path'];assert p.stat().st_size==m['bytes']
    return np.memmap(p,'<f4','r',offset=m['header'],shape=(m['n'],110))
def basis(s,t):
    q=read(P/f'{s}_{t}.json')
    with np.load(P/f'{s}_{t}.npz')as d:
        b,W,L=d['mean'],d['W'],d['spectrum']
    assert sha(b)==q['mean'] and sha(W)==q['projection']
    assert len(q['frames'])==15 and q['feature']==source(s,t)['feature_sha']
    # Approximate the unnormalized coefficient norm by its training-frame RMS.
    l2=np.sum(W.astype('f8')**2,axis=1)
    base=(W/l2[:,None])*np.sqrt(l2@L[:32])
    assert np.allclose(W@W.T,np.diag(l2),atol=2e-5)
    return np.vstack((b,base))
def field(s,t,web=False):
    q=source(s,t)
    if web:
        item=manifest(web)[f'{s}-{t}']
        assert item['plySha']==q['ply_sha'] and item['featureSha']==q['feature_sha']
        cache=T/f"{s}-{t}-{item['sha'][:12]}.npy"
        if not cache.exists():
            book,codes=unpack(s,t,'books','codes',revision=web)
            order,=unpack(s,'gs','order')
            n=len(order); f=np.zeros((n,32),'f4')
            for cb,k in zip(book.view('f2').reshape(-1,256,32).astype('f4'),codes.reshape(-1,n)):
                f+=cb[k]
            x=f.copy();x[order]=unit(f.astype('f8')).astype('f4')
            assert np.isfinite(x).all() and len(x)==q['n']
            tmp=cache.with_suffix(f'.{os.getpid()}.npy');np.save(tmp,x);tmp.replace(cache)
        return np.load(cache,mmap_mode='r')
    x=origin(s,t)[:,61:93].copy()
    assert sha(x)==q['feature_sha'] and np.isfinite(x).all()
    l=np.linalg.norm(x,axis=1)
    assert np.max(np.abs(l[l>0]-1))<1e-4
    return x
assets=read(V/'ray/data10/manifest.json')
def location(rev):return (R if rev==17 else V)/'ray/data10'
def manifest(rev):return read(location(rev)/'manifest.json') if rev==17 else assets
def unpack(s,t,*keys,revision=10):
    item=manifest(revision)[f'{s}-{t}']; b=b''.join((location(revision)/k).read_bytes()for k in item['parts'])
    assert sha(b)==item['sha']
    raw=zlib.decompress(b);assert len(raw)==item['raw']
    for key in keys:
        off,dt,n,tr=item['map'][key];w=np.dtype(dt).itemsize
        v=np.frombuffer(raw,'u1',n*w,off)
        if tr:v=v.reshape(w,n).T.copy()
        yield v.view(dt).ravel()
def split(s):
    # One in five nonoverlapping runs of 1024 nearby source Gaussians in Morton order.
    order,=unpack(s,'gs','order')
    valid=np.zeros(len(order),bool)
    valid[order]=(np.arange(len(order))//1024%5==0)
    return valid
def radio(s,web=False):
    base=V/'models' if web else V/'models/latent8'
    d=read(base/f'radio3d_{s}.json');q=source(s,'radio')
    assert d['plySha']==q['ply_sha']and d['featureSha']==q['feature_sha']
    assert d['training']==[f['view']for f in read(P/f'{s}_radio.json')['frames']]
    blob=(V/'ray'/d['parts'][0]if web else base/Path(d['parts'][0]).name).read_bytes()
    assert sha(blob)==d['sha']
    raw=zlib.decompress(blob); n,k,h=struct.unpack_from('<III',raw)
    assert n==q['n']and h==1152
    codes=np.frombuffer(raw,'<u2',n,len(raw)-2*n)
    if d.get('bits')==4:
        nibble=np.frombuffer(raw,'u1',k*h//2,12+8*h)
        v=np.stack((nibble&15,nibble>>4),-1).reshape(k,h)*np.frombuffer(raw,'<f4',h,12+4*h)+np.frombuffer(raw,'<f4',h,12)
    else:
        v=np.frombuffer(raw,'i1',k*h,12+4*h).reshape(k,h)*np.frombuffer(raw,'<f4',h,12)
    return codes,np.vstack([np.zeros((1,h),'f4'),unit(v)])
def pack(w):
    assert w.shape==(33,1152) and np.isfinite(w).all()
    scale=np.maximum(np.max(np.abs(w),1)/127,1e-18).astype('<f4')
    q=np.rint(w/scale[:,None]).clip(-127,127).astype('i1')
    return scale.tobytes()+q.tobytes()
def unroll(b):
    assert len(b)==33*(4+1152)
    return np.frombuffer(b,'i1',33*1152,4*33).reshape(33,1152)*np.frombuffer(b,'<f4',33)[:,None]
def verify():
    rows=[]
    for s in SC:
        ids,vec=radio(s)
        for t in TE:
            x=field(s,t);q=field(s,t,True);a=np.any(x!=0,1);b=ids>0;c=np.any(q!=0,1)
            assert q.shape==x.shape and len(a)==len(b) and np.array_equal(a,c)
            p=basis(s,t)
            d=source(s,t);rows.append(dict(scene=s,teacher=t,n=len(x),student=int(a.sum()),teacher_obs=int(b.sum()),common=int((a&b).sum()),coverage=float((a&b).sum()/len(x)),cosine=float((x[a]*q[a]).sum(1).mean()),native_dim=p.shape[1],feature_sha=d['feature_sha'],ply_sha=d['ply_sha']))
            print(s,t,len(x),rows[-1]['cosine'],rows[-1]['coverage'],flush=True)
    csvout('lineage',rows)
if __name__=='__main__':verify()
