"""Isolated transfer. Only a scene's 15 training cameras determine its whitening and surfel embeddings.
The fitted subspaces never mix scenes and are only used via inner products and statistics.
"""
from general9 import *
import refine8 as R
import torch.nn.functional as F
GRID=Path(os.getenv('GSN9_GRID_ROOT','/dev/shm/gsn9/render'))
def moment(t,sc):
    train=list(b.plan[sc]['train'])
    assert len(train)==15 and not set(train)&set(b.plan[sc]['test'])
    total=first=None;count=0;proof=[]
    g=(torch.arange(32)+.5)/32
    def sample(x):
        h,w=x.shape[1:]
        return F.normalize(x[:,(g*h).long()[:,None],(g*w).long()].flatten(1),dim=0)
    for v in train:
        native,enc,_,rgb=R.read_grid(t,sc,v)
        a=sample(native)
        if enc is not None:a=torch.cat([a,sample(enc)])
        a=a.double()
        if total is None:total=torch.zeros(len(a),len(a),dtype=a.dtype);first=total[0].clone()
        total+=a@a.T;first+=a.sum(1);count+=a.size(1)
        proof.append(dict(view=v,rgb=rgb,native=sha(native.numpy()),encoder=sha(enc.numpy())if enc is not None else ''))
    mu=first/count
    C=total/count-torch.outer(mu,mu)
    L,P=torch.linalg.eigh(C)
    L,P=L.flip(0),P.flip(1)
    W=P[:,:32].T/(L[:32,None]+L[32:].clamp_min(0).mean()).pow(.25)
    assert count==15*1024 and torch.isfinite(W).all()
    return dict(mean=mu.float().numpy(),W=W.contiguous().float().numpy(),spectrum=L.numpy()),proof

def lift(t,sc,basis):
    with np.load(TMP/'rays'/f'{sc}.npz')as z:
        peak=z['peak'];xy=z['xy'];views=z['views'].tolist()
        assert views==b.plan[sc]['train']
    with np.load(b.j.HERE/f'models/surface_{sc}.npz')as z:surface=z['surface'].T
    cache=[]
    first=torch.zeros((len(peak[0]),32));mass=torch.zeros(len(first))
    for i,v in enumerate(views):
        grid,size=R.representation(t,sc,v,basis)
        ids=np.flatnonzero(peak[i]>0)
        x=F.normalize(R.grid7.sample(grid,np.asarray(size),xy[i,ids].astype('f4')),dim=1)
        w=torch.as_tensor((surface[i,ids].astype('f4')+.5*peak[i,ids])/255.)
        first[ids]+=w[:,None]*x;mass[ids]+=w;cache.append((ids,x,w))
    center=F.normalize(first,dim=1)
    out=torch.zeros_like(center)
    for ids,x,w in cache:
        weight=w*((x*center[ids]).sum(1)-1.).exp()
        out[ids]+=weight[:,None]*x
    result=F.normalize(out,dim=1).numpy()
    assert np.isfinite(result).all()and np.array_equal(np.linalg.norm(result,axis=1)>0,peak.max(0)>0)
    return result

def extract(t,sc):
    R.TMP=GRID
    path=TMP/f'features/{sc}_{t}.npy'
    dest=W/'local';dest.mkdir(exist_ok=True)
    proof=dest/f'{sc}_{t}.json'
    if proof.exists() and path.exists():return
    for f in [GRID/'grids'/t/sc/'READY',TMP/f'rays/{sc}.ready']:
        for _ in range(1200):
            if f.exists():break
            time.sleep(1)
        else:raise FileNotFoundError(f)
    with torch.no_grad():
        basis,frames=moment(t,sc)
        f=lift(t,sc,basis)
    np.save(path,f)
    np.savez(dest/f'{sc}_{t}.npz',**basis)
    proof.write_text(json.dumps(dict(teacher=t,scene=sc,frames=frames,feature=sha(f),projection=sha(basis['W']),
                                     mean=sha(basis['mean']),n=len(f),valid=int((f*f).sum(1).astype(bool).sum())),indent=1))
    print(sc,t,f.shape,sha(f),flush=True)

def probe(sc):
    z=None
    for t in T:
        z=load(sc,t,'local',z)
        probes(z,t,'local')
        get_seeds(sc,t,'local')
        z.prompts=None
    del z;gc.collect()
if __name__=='__main__':
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        if name in T:
            for sc in SC:extract(name,sc)
        elif name in SC:probe(name)
        else:raise ValueError(name)
