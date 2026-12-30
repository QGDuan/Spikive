"""Train a projection-aware graph of independently inferred superpoints."""
from self12_train import *
import scipy.sparse as sp
lib=ct.CDLL(str(tmp/'tree.so'))
lib.micro.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_float,ct.c_void_p]
lib.micro.restype=ct.c_int
def dist(a,b):
    return np.einsum('ij,ij->i',a,b)
def pool(arg):
    sc,t,v,cap=arg
    tm=time.monotonic()
    x,f,c,valid,g,a=read(sc,t)
    n,k=g.shape
    with np.load(tmp/(sc+'.npz'))as z:h=z['g'];theta=z['w']
    tree=np.load(tmp/f'{sc}_{t}_{v}.npy')
    code=np.zeros(n,dtype='i4')
    cnt=lib.micro(n,len(tree),tree.ctypes.data,float(cap),code.ctypes.data)
    print(sc,t,v,cap,cnt,'init',np.percentile(np.bincount(code),[25,50,75,95]),flush=True)
    assert np.max(code)<cnt
    # route singleton outliers to the most relevant incident component
    with np.load(adj/f'rays/{sc}.npz')as z:vis=z['peak'].sum(0)
    hi=min(8191,max(128,n//32))
    activity=np.bincount(code,weights=vis)
    label=np.argsort(-activity,kind='stable')[:hi]
    m=np.zeros(cnt,'i4');m[label]=np.arange(1,len(label)+1)
    new=m[code]
    for it in range(5):
        inds=np.flatnonzero((new==0)&valid)
        if not len(inds):break
        mates=np.column_stack([g[inds],h[inds]]).astype('i4')
        score=np.column_stack([np.ones((len(inds),k),'f4')*.25,theta[inds]])
        pick=np.full(len(inds),-1,'i4')
        vals=np.zeros(len(inds),'f4')
        for j in range(mates.shape[1]):
            r=mates[:,j]
            q=(dist(f[inds],f[r])+1)**3*score[:,j]
            sel=(new[r]>0)&(q>vals)
            pick[sel]=r[sel]
            vals[sel]=q[sel]
        new[inds[pick>=0]]=new[pick[pick>=0]]
        if not (pick>=0).any():break
    new[~valid]=0
    k=int(new.max())+1
    assert k<65536
    # Visibility-weighted class means
    support=np.sqrt(vis)
    S=sp.csr_matrix((support,(new,np.arange(n))),shape=(k,n))
    mass=S.sum(1).A.ravel()
    F=(S@f)/np.maximum(1.e-6,mass[:,None])
    fl=np.linalg.norm(F,axis=1)
    F/=np.maximum(1.e-6,fl[:,None])
    C=(S@c)/np.maximum(1.e-6,mass[:,None])
    X=(S@x)/np.maximum(1.e-6,mass[:,None])
    def edges(g,w):
        i=np.repeat(new,g.shape[1]);j=new[g.ravel()]
        sel=(i!=j)&(j>0)&(i>0)&(w.ravel()>0)
        x=sp.csr_matrix((w.ravel()[sel],(i[sel],j[sel])),shape=(k,k));x=x+x.T
        return x/max(1,x.sum()/len(x.data))
    p0=edges(h,theta)
    p1=edges(g,np.ones_like(g,dtype='f4'))
    a,b=(p0+p1).nonzero();a=a.astype('i4');b=b.astype('i4')
    v0=p0[a,b].A1;v1=p1[a,b].A1
    # Calibrate separation from the shuffled-versus-physical pair histograms
    ids=np.flatnonzero(valid);rng=np.random.default_rng(442)
    null=dist(f[ids],f[rng.permutation(ids)])
    near=dist(f[ids],f[g[ids,rng.integers(12,size=len(ids))]])
    hist=lambda u:np.histogram(u,256,(-1,1))[0]/len(u)
    T=(np.argmax(np.cumsum(hist(null)-hist(near)))+1)/128-1
    info=dict(code=new.astype('u2'),F=F,C=C,X=X,fl=fl,mass=mass,size=np.bincount(new).astype('f4'),i=a,j=b,v0=v0,v1=v1,T=float(T),N=n)
    np.savez(tmp/f'{sc}_{t}_{v}_{cap}.npz',**info)
    print(sc,t,v,cap,k,'done',len(a),np.percentile(mass,[25,50,75,95]),round(T,3),round(time.monotonic()-tm,2),flush=True)
if __name__=='__main__':
    scenes=os.environ.get('SEL_SC','horse garden room truck lounge bonsai scan97 scan24').split()
    teachers=os.environ.get('SEL_T','sam1 sam2 dinov3 radio').split()
    with ProcessPoolExecutor(max_workers=int(os.environ.get('SEL_JOBS',5)))as p:
        list(p.map(pool,[(sc,t,v,int(sys.argv[-1]))for t in teachers for sc in scenes for v in sys.argv[1:-1]]))
