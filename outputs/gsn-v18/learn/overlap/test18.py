"""Independent analytic checks of projected covariances and packed decoder inputs."""
from make18 import *

def analytic():
    n=4
    x=np.zeros((n+1,110),dtype='f')
    x[:,57]=1
    x[1,:3]=[2,0,0];x[2,:3]=[0,0,3];x[-1,:3]=[4,0,0]
    parent=np.array([0,1,2,3,1])
    xyz,F=covariance(x,parent,n,x[:,55:57])
    assert xyz[1,0]==3
    assert np.allclose(F[1].T@F[1],np.diag([2,1,0]))
    adj=np.tile(np.arange(n,dtype='u4'),(n,3))
    gap=project(xyz,F,adj)
    assert gap[0,1]==gap[1,0]==3 and gap[3,0]==0 and np.isinf(gap[0,2])
    assert np.array_equal(project(xyz*8,F*8,adj),gap)
    R=np.array([[0.,0.,-1.],[1.,0.,0.],[0.,1.,0.]])
    assert np.array_equal(project((xyz@R).astype('f'),F@R,adj),gap)

def project_sample(x,ids,other,logs,u):
    def axes(k):
        q=x[k,57:61].astype(float)
        w,i,j,l=(q/np.linalg.norm(q,axis=1)[:,None]).T
        a=np.stack((1-2*(j*j+l*l),2*(i*j+w*l),2*(i*l-w*j)),axis=1)
        b=np.stack((2*(i*j-w*l),1-2*(i*i+l*l),2*(j*l+w*i)),axis=1)
        d=np.sum(a*u,axis=1)**2*np.exp(2*logs[k,0].astype(float))
        d+=np.sum(b*u,axis=1)**2*np.exp(2*logs[k,1].astype(float))
        return d
    def mass(k):
        return np.exp(x[k,55].astype(float)+x[k,56])/(1.+np.exp(-x[k,54].astype(float)))
    second=other[ids]
    p=mass(ids)/(mass(second)+mass(ids)+1e-35)
    dx=(x[ids,:3].astype(float)-x[second,:3])
    # Scalar total variance formula for each two-component family.
    return p*axes(ids)+(1-p)*axes(second)+p*(1-p)*np.sum(dx*u,axis=1)**2

def empirical(s,t):
    import scale_pack
    tag=s+'_'+t
    x,parent,adj,record=data(s,t)
    n=len(adj);rng=np.random.default_rng(17018)
    others=np.arange(n)
    others[parent[n:]]=np.arange(n,len(x))
    # An equal-size sample of random source edges and definitely split source edges.
    src=np.r_[rng.integers(0,n,512),rng.choice(parent[n:],512)]
    k=rng.integers(0,12,len(src));dst=adj[src,k]
    center,_=covariance(x,parent,n,x[:,55:57])
    d=center[src].astype(float)-center[dst]
    r=np.linalg.norm(d,axis=1)
    u=d/np.where(r>0,r,1.)[:,None]
    for arm in ['U16','pure']:
        root=RAM if arm=='U16'else RAM/arm
        y=np.load(root/(tag+'.npy'),mmap_mode='r')
        logs=x[:,55:57] if arm=='U16'else scale_pack.read_scale(s,t,x,'pure')
        den=project_sample(x,src,others,logs,u)+project_sample(x,dst,others,logs,u)
        value=r**2/np.where(r>0,den,1.)
        value=np.minimum(65504.,value).astype('<f2')
        assert np.array_equal(value,y[src,k]),tag
    return 2*len(src)
if __name__=='__main__':
    import scale_pack
    if not __debug__:raise RuntimeError('Assertions required')
    scale_pack.scale_lock()
    analytic()
    with ThreadPoolExecutor(2)as pool:
        values=list(pool.map(lambda x:empirical(*x),[(s,t)for s in SCENES for t in TEACHERS]))
    print('Symmetry, coincident and normal edges, translation-free covariance, rotation and scale checks passed.')
    print(sum(values),'samples re-evaluated with scalar WXYZ formulas, both geometries, all 32 native branches.')
