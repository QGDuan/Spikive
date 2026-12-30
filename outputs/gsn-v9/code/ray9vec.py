from ray9pack import *
import tempfile,sys,time,export8,os
from scipy.special import expit
from scipy.spatial.transform import Rotation
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def assign(a,book):
    key=(-.5*(book*book).sum(1)).astype('f4')
    out=np.empty(len(a),'u1')
    for j in range(0,len(a),4096):
        z=a[j:j+4096]@book.T
        z+=key
        out[j:j+len(z)]=z.argmax(1)
    return out

def quantize(f,levels=8,train=14000,rounds=8):
    """Scene-local codebooks on frozen vectors, no test-view images or label access."""
    rg=np.random.default_rng(328)
    alive=np.any(f!=0,1)
    residual=f.copy();out=np.zeros_like(f)
    ix=rg.choice(np.flatnonzero(alive),min(train,np.count_nonzero(alive)),replace=False)
    books=np.empty((levels,256,32),'f4')
    codes=np.empty((levels,len(f)),'u1')
    for i in range(levels):
        x=residual[ix]
        cb=x[rg.choice(len(x),256,replace=False)].copy()
        cb[0]=0
        for epoch in range(rounds):
            closest=assign(x,cb)
            count=np.bincount(closest,minlength=256).clip(1)
            for j in range(32):
                cb[:,j]=np.bincount(closest,weights=x[:,j],minlength=256)/count
            cb[0]=0
        ids=assign(residual,cb)
        assert not np.any(ids[~alive])
        books[i]=cb
        codes[i]=ids
        v=cb[ids]
        residual-=v;out+=v
    out/=np.maximum(1.e-8,np.linalg.norm(out,axis=1,keepdims=True))
    sim=np.sum(out[alive]*f[alive],1)
    return books,codes,sim.mean(),np.percentile(sim,5)

def setup():
    from dtu_scene import build
    global ray
    with tempfile.TemporaryDirectory()as tmp:ray=build(Path(tmp))

def infer(sc,t):
    import dtu_scene,click8
    begin=time.monotonic()
    base=unpack(sc)
    cams=click8.read_cameras(sc)
    order0=np.load(T/(sc+'-order.npy'))
    header,arr=export8.restore(sc,t)
    n=len(arr);z=Enc()
    name=t+'_refine';r=ROOT.parent/'gsn-split/models'
    prior=r/name;g=r/(name+'_cascade')
    f=np.ascontiguousarray(arr[:,61:93]);sha=hashlib.sha256(f).hexdigest()
    assert sha==json.loads((g/f'surface_{sc}.json').read_text())['semantics']
    mu=f.mean(0,dtype=np.float64)
    moment=f.T@f/n;cov=moment-np.outer(mu,mu)
    rank=np.clip(cov.trace()**2/max(float(np.square(cov).sum()),1.e-12),1,32)
    z.add('stats',np.r_[mu,max(1.e-6,1.-float(mu@mu)),rank].astype('f8'))
    z.add('selector',np.fromfile(prior/'selector.bin','<f4'))
    z.add('cascade',np.fromfile(g/'stop.bin','<f4'))
    z.add('relax',np.fromfile(g/'reliability.bin','<f4'))
    angles=Rotation.from_quat(arr[:,[58,59,60,57]]).as_matrix()[:,:,:2]*np.exp(arr[:,55:57].astype(float))[:,None,:]
    geo=np.ascontiguousarray(arr[:,:3]),angles,expit(arr[:,54].astype(float))
    for key in base:
        if not key.startswith('pick'):continue
        target=dtu_scene.render(ray,geo,cams[int(key[4:])],1,False)[0].ravel()
        delta=target^base[key]
        z.add(key,delta)
    del arr,geo,angles,base
    raybytes=len(zlib.compress(z.buf,3))
    books,codes,avg,p05=quantize(f,levels=9)
    z.add('books',books)
    z.add('codes',codes[:,order0])
    total=z.save(n,T/'vec',sc+'-'+t)
    ret=dict(scene=sc,teacher=t,n=n,raw=sha,levels=9,cos=float(avg),p05=float(p05),ray_bytes=raybytes,bytes=total,secs=round(time.monotonic()-begin,1))
    print(ret,flush=True)
    return ret
def one(args):return infer(*args)
if __name__=='__main__':
    import csv
    scs=sys.argv[1:]or SCENES
    todos=[(sc,t)for sc in scs for t in TEACHERS]
    with ProcessPoolExecutor(max_workers=4,initializer=setup)as pool:
        rows=list(pool.map(one,todos))
    with (ROOT/'metrics/ray9raw.csv').open('w')as f:
        writer=csv.DictWriter(f,rows[0].keys());writer.writeheader();writer.writerows(rows)
    print('total',sum(r['bytes']for r in rows),sum(r['ray_bytes']for r in rows),sum(r['n']for r in rows))
