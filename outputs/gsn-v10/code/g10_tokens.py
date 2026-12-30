"""Build teacher-specific memberships and geometry. No learned parameters from another teacher."""
from g10_common import *
import native8,prompt8
def geometry(sc):
    path=TMP/f'net/{sc}/geo.npz'
    if path.is_file():return
    from scipy.spatial import cKDTree
    _,a=E.restore(sc,'rgb')
    xyz=np.ascontiguousarray(a[:,:3])
    del a
    n=len(xyz)
    adj=cKDTree(xyz).query(xyz,k=13,workers=2)[1].astype('u4')
    ids=np.arange(n)[:,None]
    valid=adj!=ids
    valid[:,-1]=valid[:,:-1].sum(1)<12
    adj=adj[valid].reshape(n,12)
    assert np.all(adj!=ids)
    with np.load(TMP/f'rays/{sc}.npz')as z:
        peak=z['peak'];assert z['views'].tolist()==b.plan[sc]['train']
    c=np.rint(np.where(peak>.0005,peak/.1,0.)*255).clip(0,255).astype('u1')
    with np.load(b.j.HERE/f'models/surface_{sc}.npz')as z:surface=z['surface'].T.copy()
    assert c.shape==surface.shape==(15,n)
    proof(sc,'geo',dict(scene=sc,xyz=sha(xyz),n=n,views=b.plan[sc]['train'],surface=sha(surface),adj=sha(adj),c=sha(c)))
    save_npz(path,c=c,surface=surface,adj=adj)
    print('geometry',sc,n,flush=True)

def tokenize(sc,t):
    path=TMP/f'net/{sc}/{t}.npz'
    if path.exists():return
    wait(path.with_name('geo.npz'))
    with np.load(path.with_name('geo.npz'))as geo:c=geo['c']
    n=c.shape[1]
    if t in ('sam1','sam2'):
        if t=='sam2':wait(TMP/f'prompt/sam2/grid/{sc}/READY')
        buf,win,*rest=prompt8.tokens(sc,t)
    else:
        wait(GRID/t/sc/'READY')
        import cv2
        cv2.setNumThreads(1)
        import inspect
        if not hasattr(native8,'GSN10_GRID'):
            native8.GSN10_GRID=GRID
            exec(inspect.getsource(native8.segments).replace("TMP/f'grids/","GSN10_GRID/f'"),native8.__dict__)
        buf,win,*rest=native8.table(sc,t)
    assert struct.unpack_from('<II',buf)==(n,15)
    arrays={'label':np.zeros((15,n),'<u2')}
    pos=8;proofs=[]
    for i,v in enumerate(b.plan[sc]['train']):
        h,w,l=struct.unpack_from('<III',buf,pos);pos+=12
        q=np.frombuffer(buf,'u1',w,pos);pos+=w
        D=np.frombuffer(buf,'u1',h*(l+2),pos).reshape(h,l+2);pos+=h*(l+2)
        keys=np.frombuffer(buf,'<u2',n,pos);pos+=2*n
        conf=np.frombuffer(buf,'u1',n,pos);pos+=n
        # Force dictionary row zero to mean empty, including all invisible nodes.
        if D[0].any():D=np.vstack((np.zeros((1,l+2),'u1'),D));keys=keys+1
        assert np.max(abs(conf.astype('i4')-c[i]))<=1
        arrays['label'][i]=np.where(c[i],keys,0)
        qrow,rev=np.unique(D.view(('V',D.shape[1])).ravel(),return_inverse=True)
        D=qrow.view('u1').reshape(-1,l+2)
        arrays['label'][i]=rev[arrays['label'][i]]
        assert not D[0].any()and D.shape[0]<65536
        arrays[f'dict{i}']=D;arrays[f'quality{i}']=q
        winner=D[:,:2].copy().view('u2').ravel()[arrays['label'][i]]
        assert np.array_equal(winner,win[i])
        proofs.append(dict(view=v,dictionary=sha(D),quality=sha(q),size=w,states=len(D),visible=int((winner>0).sum())))
    assert pos==len(buf)
    proof(sc,t,dict(scene=sc,teacher=t,backend='own_grid_prompts'if t in ('sam1','sam2')else 'own_ward',
                    labels=sha(arrays['label']),winners=sha(win),views=proofs))
    save_npz(path,**arrays)
    print('tokens',sc,t,np.count_nonzero(win),path.stat().st_size,flush=True)

if __name__=='__main__':
    name=sys.argv[1]
    if name in ('sam1','sam2'):torch.cuda.set_per_process_memory_fraction((1150*2**20)/torch.cuda.get_device_properties(0).total_memory)
    for sc in sys.argv[2:]or SC:
        if name=='geo':geometry(sc)
        else:tokenize(sc,name)
