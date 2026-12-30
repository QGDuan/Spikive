"""Re-estimate feature competitions at native pre-PCA dimensionality on training cameras."""
from spatial12 import *
def one(task):
    t,sc=task
    with np.load(R/f'eval/rays/{sc}.npz')as z: xy,peak,views=z['xy'],z['peak'],z['views'].tolist()
    assert views==plan[sc]['train'] and set(views).isdisjoint(plan[sc]['test'])
    dst=R/f'detail/{t}_{sc}';dst.mkdir(exist_ok=True,parents=True)
    for ix,v in enumerate(views):
        path=dst/f'{v}.npz'
        if path.exists():continue
        f=R/'grids'/t/sc/f'{v}.npy'
        for _ in range(600):
            if f.exists():break
            time.sleep(.5)
        grid=np.load(f).astype('f4')
        with np.load(T/sc/f'{v}.npz')as z:
            parcel=z['xy'].astype('i4')
        h,w=parcel.shape;m=parcel.max()+1
        with Image.open(workspace(sc)/'images_undistorted'/plan[sc]['files'][str(v)])as im:
            rgb=np.asarray(im.convert('RGB'))
        H,W=rgb.shape[:2]
        lab=cv2.cvtColor(cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA).astype('f4')/255,cv2.COLOR_RGB2Lab)
        ind=parcel.ravel()
        pool=sp.csr_matrix((np.ones(h*w,'f4'),(ind,np.arange(h*w))),shape=(m,h*w))
        mass=np.bincount(ind)[:,None].astype('f4')
        C=norm((pool@lab.reshape(-1,3))/mass)
        a=np.r_[parcel[1:].ravel(),parcel[:,1:].ravel()]
        b=np.r_[parcel[:-1].ravel(),parcel[:,:-1].ravel()]
        adj=sp.csr_matrix((np.ones(len(a),'f4'),(a,b)),shape=(m,m));adj=adj+adj.T
        # Deterministic teacher-independent JL projection preserves the high-dimensional inner products
        # while keeping the hierarchy inexpensive. Not shared between datasets as a learned prior.
        rng=np.random.default_rng(127)
        X=(rng.standard_normal((192,len(grid)),dtype='f4')@grid.reshape(len(grid),-1)).reshape(192,*grid.shape[1:])
        X=X/np.maximum(np.linalg.norm(X,axis=0,keepdims=True),1.e-8)
        samples=cv2.resize(X.transpose(1,2,0),(w,h),interpolation=cv2.INTER_LINEAR)
        B=pool@samples.reshape(-1,192)/mass
        V=norm(B/np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1.e-10))
        data={}
        for k,color in [('base',.5),('color',1.)]:
            c,life=tree(np.column_stack((V,color*C)),adj)
            data[k]=c;data[k+'_life']=life
        with path.with_suffix('.part').open('wb')as file:np.savez(file,**data)
        path.with_suffix('.part').replace(path)
        print(t,sc,v,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(one,[(t,sc)for t in ['dinov3','radio']for sc in plan]))
