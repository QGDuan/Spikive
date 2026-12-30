"""Paired SAM encoder vs native upscaler. Only training camera embeddings enter any point vector."""
from g10_common import *
import torch.nn.functional as F
from grid7 import sample
from refine8 import resize
root=Path(__file__).resolve().parents[1]
tmp=Path(os.environ['P11_TMP']);grids=Path(os.environ['U11'])/'grids/sam1'
mroot=root/'models/up11'
u=lambda x:F.normalize(x,dim=0)
def fit(xs):
    g=(torch.arange(32)+.5)/32
    data=[]
    for x in xs:
        h,w=x.shape[-2:]
        data.append(u(x[:,(g*h).long()[:,None],(g*w).long()].flatten(1)).T.double())
    a=torch.cat(data,dim=0)
    mu=a.mean(0);z=a-mu
    s,p=torch.linalg.eigh(z.T@z/len(z));s=s.flip(0);p=p.flip(1)
    floor=s[32:].clamp_min(0).mean() if len(s)>32 else 0
    W=p[:,:32].T/(s[:32,None]+floor).clamp_min(1.e-12).pow(.25)
    return mu.float(),W.float()
def proj(x,mu,W):
    return (W@(u(x).flatten(1)-mu[:,None])).reshape(len(W),*x.shape[1:])
def pull(xs,size,peak,surf,xy):
    cache=[]
    first=torch.zeros((len(peak[0]),len(xs[0])),dtype=torch.float32)
    for j,grid in enumerate(xs):
        ids=np.flatnonzero(peak[j]>0)
        val=F.normalize(sample(grid.contiguous(),np.asarray(size[j]),xy[j,ids].astype('f4')),dim=1)
        w=torch.as_tensor((surf[j,ids].astype('f4')+.5*peak[j,ids])/255.)
        first[ids]+=w[:,None]*val
        cache.append((ids,val,w))
    center=F.normalize(first,dim=1);del first
    out=torch.zeros_like(center)
    for ids,val,w in cache:
        weight=w*((val*center[ids]).sum(1)-1.).exp()
        out[ids]+=weight[:,None]*val
    a=F.normalize(out,dim=1).numpy()
    assert np.isfinite(a).all() and np.array_equal(np.linalg.norm(a,axis=1)>0,peak.max(0)>0)
    return a
def run(sc):
    t0=time.monotonic()
    with np.load(tmp/f'rays/{sc}.npz')as z:
        peak,xy,views=z['peak'],z['xy'],z['views'].tolist()
    assert views==b.plan[sc]['train'] and not set(views)&set(b.plan[sc]['test'])
    with np.load(b.j.HERE/f'models/surface_{sc}.npz')as z:surface=z['surface'].T
    ref={(int(r['view']),r['layer']):r['checksum']for r in read(H/'metrics/r10_extract_sam1.csv')if r['scene']==sc}
    saved=np.load(H.parent/f'gsn-v9/models/general9/local/{sc}_sam1.npz')
    mu=torch.as_tensor(saved['mean']);W=torch.as_tensor(saved['W'])
    sizes=[];enc=[];up=[]
    for v in views:
        with np.load(grids/sc/f'{v}.npz')as z:
            assert all(sha(z[k])==ref[v,k]for k in ('encoder','native'))
            sizes.append(z['rgb'][:2].tolist())
            enc.append(torch.tensor(z['encoder'],dtype=torch.float32))
            up.append(torch.tensor(z['native'],dtype=torch.float32))
    mE,WE=fit(enc);mU,WU=fit(up)
    np.savez(mroot/(sc+'.npz'),mE=mE,WE=WE,mU=mU,WU=WU)
    def grid(mode,e,h):
        if mode=='E0':return e
        if mode=='U0':return h
        if mode=='L0':return resize(h,e.shape[1:],'area')
        if mode=='E1':return u(proj(e,mE,WE))
        if mode=='U1':return u(proj(h,mU,WU))
        if mode=='J1':return u(proj(h,mu[:32],W[:,:32])+resize(proj(e,mu[32:],W[:,32:]),h.shape[1:]))
        if mode=='EB':return u(resize(proj(e,mE,WE),h.shape[1:]))
        raise KeyError(mode)
    rows=[]
    ply=json.loads((H/'ply'/sc/'sam1.json').read_text())
    for mode in ['J1','E1','U1','EB','U0','L0','E0']:
        path=tmp/'features'/f'{sc}_{mode}.bin'
        if path.exists():a=np.memmap(path,dtype='f4',mode='r').reshape(len(peak[0]),-1)
        else:
            xs=[grid(mode,e,h) for e,h in zip(enc,up)]
            a=pull(xs,sizes,peak,surface,xy)
            a.tofile(path);del xs
        check=sha(a)
        if mode=='J1':
            native=np.memmap(H/'ply'/sc/'sam1.ply',offset=ply['header'],shape=(ply['n'],110),mode='r',dtype='<f4')[:,61:93]
            err=float(np.max(np.abs(a-native)))
            assert err<5e-6,(err,check,ply['feature_sha'])
        rows.append(dict(scene=sc,mode=mode,n=len(a),dimension=a.shape[1],nonzero=int(np.any(a,1).sum()),sha=check,ref_sha=ply['feature_sha'],max_joint_abs=err if mode=='J1' else ''))
        del a
        print(sc,mode,round(time.monotonic()-t0,2),check[:8],ply['feature_sha'][:8],flush=True)
    write(root/f'metrics/u11_sources_{sc}.csv',rows)
if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.inference_mode():
        for sc in (sys.argv[1:]or ['scan97','horse','garden','room','lounge','truck','bonsai','scan24']):
            while not (tmp/f'rays/{sc}.npz').exists() or not all((grids/sc/f'{v}.npz').exists()for v in b.plan[sc]['train']):time.sleep(1)
            run(sc)
