"""Dimensionless spatial evidence based on this field's own firing population."""
from state22 import *
def descriptor(tag,rows,xcode):
    sc,t=tag.split('_')
    p=LIVE/sc/f'{t}.ply';desc=meta(p)
    base=meta(J/f'metrics/fits/{tag}.state.json')
    n=base['n']
    x=np.memmap(p,'<f4',mode='r',offset=desc['header'],shape=(desc['n'],110))
    xyz=x[:n,:3].copy()
    ids=np.load(p.with_suffix('.parent.npy'))[n:]
    if len(ids):
        def mass(y):return np.exp(y[:,55].astype(float)+y[:,56])/(1.+np.exp(-y[:,54].astype(float)))
        a=mass(x[ids]);b=mass(x[n:])
        xyz[ids]=xyz[ids]+(x[n:,:3]-xyz[ids])*(b/(a+b+1e-35))[:,None]
    assert sha(xyz)==meta(HERE/f'metrics/proof/{tag}_U20')['model']['xyz']
    xyz=xyz.astype('d')
    with np.load(X/f'compact/spread/{tag}.npz')as a:code=a['codes']
    with np.load(L/f'record/{tag}.npz')as a:
        idx=a['idx'][a['age']<65535]
        seeds=a['seed']
    # Radius of gyration + mean sampling footprint of the first neuron.
    adj=np.memmap(R/f'stage/{sc}.adj','<u4',mode='r',shape=(n,12))
    count=np.bincount(code,minlength=K).clip(1)
    def agg(x):return np.bincount(code,weights=x,minlength=K)/count
    center=np.stack([agg(v)for v in xyz.T],1)
    variance=agg(np.sum((xyz-center[code])**2,1))
    moments=[];values=[];detail=[]
    for i,s in enumerate(seeds):
        active=xyz[idx[np.searchsorted(idx,i*n):np.searchsorted(idx,(i+1)*n)]-i*n]
        mu=active.mean(0)
        v=np.sum((active-mu)**2)/len(active)+np.sum((xyz[adj[s]]-xyz[s])**2)/12
        v=max(v,1.e-20)
        ds=np.log1p((variance+((center-mu)**2).sum(1))/v)
        dj=np.log1p(((xyz[rows[i]]-mu)**2).sum(1)/v)
        values.append(np.stack((ds,np.exp(-ds)),axis=1))
        detail.append(np.stack((dj-ds[xcode],np.exp(-dj)-np.exp(-ds[xcode])),axis=1))
        moments.append((len(active),*mu,v))
    return np.array(values,'f'),np.array(detail,'f'),np.array(moments)
def spatial(tag):
    with np.load(L/f'fit/{tag}.npz')as f:
        a,b,m=descriptor(tag,f['rows'],f['code'])
    np.savez(L/f'fit/{tag}.radial',x=a,h=b,m=m)
    (J/f'metrics/fits/{tag}.radial.json').write_text(json.dumps(dict(x=sha(a),h=sha(b),moments=sha(m))))
    print(tag,len(a),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(5)as pool:
        list(pool.map(spatial,[job(s,t)for s in SCENES for t in FIELDS]))

