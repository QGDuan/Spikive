"""Self stimulation under reprojected training-camera perturbations.
All responses, projection keys and network coefficients are learned separately for each cloud.
"""
from fit12 import *
multi=bool(os.getenv("MULTI12"))
def cues(sc,t,v):
    if t.startswith('sam'):
        import groups12
        p=R/("stim3" if multi else "stim")/t/sc/f'{v}.npz'
        for _ in range(1200):
            if p.is_file():break
            time.sleep(.5)
        with np.load(p)as z:
            x,y=z['xy'].T
            raw=np.unpackbits(z['signal'],axis=-1)[:,:,:int(z['w'])]
            q=z['quality'];H,W=z['shape']
        _,h,w=raw.shape
        sample=raw[:,y.astype(int).clip(0,h-1),x.astype(int).clip(0,w-1)]
        # Fold repeated responses by region Jaccard. Small regions need full resolution.
        mass=raw.sum((1,2)).astype('f4')
        ch=np.where((mass>0)&(mass<h*w*.75)&(sample.diagonal()>0))[0]
        ch=ch[np.argsort(-q[ch])]
        if len(ch)==0:raise ValueError(sc)
        M=sample[ch,::3 if multi else 1].astype('f4')
        G=M@M.T
        agree=2*G/np.maximum(G.diagonal()[:,None]+G.diagonal()[None],1)
        anchors=[];count=np.zeros(len(ch))
        for k in range(len(ch)):
            if len(anchors) and agree[k,anchors].max()>.75:count[anchors[np.argmax(agree[k,anchors])]]+=1
            else:anchors.append(k);count[k]=1
        idx=ch[anchors]
        a=mass[idx]
        # Independent response probabilities from the matching frozen decoder.
        conf=q[idx].clip(.01,1)
        centers=np.stack((x[idx],y[idx]),1)
        row=raw[idx].reshape(len(idx),-1)
        quality=np.column_stack((conf,a/(h*w),count[anchors],centers)).astype('f4')
        return row,quality,(H,W,h,w)
    with np.load(T/sc/f'{v}.npz')as z:parcel=z['xy'];H,W=z['shape']
    h,w=parcel.shape
    with np.load(R/f'detail/{t}_{sc}/{v}.npz')as z:
        c=z['base'];life=z['base_life']
    # Retain all distinct long-lived feature assemblies across levels.
    lab,ix=np.unique(c,return_inverse=True)
    L=ix.reshape(c.shape)[:,parcel.ravel()]
    count=np.bincount(L.ravel())
    confidence=life[lab]
    seg=np.zeros((len(lab),h*w),'u1')
    for y in L:seg[y,np.arange(len(y))]=1
    a=seg.sum(1)/(h*w)
    keep=(a<.75)&(a>0)
    quality=np.column_stack((confidence,a,np.ones(len(a)),np.zeros((len(a),2)))).astype('f4')
    return seg[keep],quality[keep],(H,W,h,w)
def compress(sc,t):
    path=R/('triple' if multi else 'v12cue')/f'{sc}_{t}.npz'
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():return
    start=time.monotonic()
    with np.load(R/f'eval/rays/{sc}.npz')as z:
        xy,peak,views=z['xy'],z['peak'],z['views'].tolist()
    assert views==plan[sc]['train'] and set(views).isdisjoint(plan[sc]['test'])
    F,a=readcloud(sc,t);n=len(F)
    K=2048
    xyz=a[:,:3].copy()
    rng=np.random.default_rng(4127)
    basis=torch.zeros((n,128),device='cuda')
    mats=[]
    for i,v in enumerate(views):
        mask,q,(H,W,h,w)=cues(sc,t,v)
        x,y=xy[i].astype('f4').T
        u=np.minimum(w-1,(x+.5)*w/W);b=np.minimum(h-1,(y+.5)*h/H)
        idx=u.astype('i4')+b.astype('i4')*w
        weight=np.minimum(peak[i]*10,1)**.5
        mass=q[:,1]
        quality=q[:,0]
        d=gpu(rng.standard_normal((len(q),128),dtype='f4'))
        strength=(np.maximum(quality,.01)**.5/np.maximum(mass,1e-5)**.25)
        m=gpu(mask).half()
        grid=normalize((m.T@(d*gpu(strength[:,None])).half()).float())
        basis+=grid[gpu(idx)]*gpu(weight[:,None])
        mats.append((m,q,gpu(idx),gpu(weight)))
    normF=gpu(F)
    # A vertex always carries its own 3D embedding. This suppresses mistaken broad co-response.
    H=torch.cat((normalize(basis),.55*normF),dim=1)
    if multi:
        c=np.fromfile(R/'learn'/'contrast'/f'{sc}_{t}.idx','<u2').astype('i8')
    else:c=fit(H,np.linalg.norm(F,axis=1)>0,K,rng)
    del H,basis
    channel=gpu(c)
    nr=torch.bincount(channel,minlength=K).float().clamp_min(1)
    desc=torch.zeros((K,32),device='cuda').index_add_(0,channel,normF)/nr[:,None]
    outputs={}
    for i,(m,q,idx,w)in enumerate(mats):
        ix=w.nonzero().flatten()
        C=torch.sparse_coo_tensor(torch.stack((channel[ix],idx[ix])),w[ix],size=(K,m.shape[1])).coalesce()
        total=torch.sparse.sum(C,1).to_dense();total[0]=0.
        A=torch.sparse.mm(C,m.T.float())/total[:,None].clamp_min(1e-6)
        A[0]=0.;A=A.clamp(0,1)
        active=(A.max(0).values>0)
        # Feature concentration and response visibility estimated solely from this model.
        region=A.T*total[None]
        Rsum=region.sum(1).clamp_min(1e-8)
        mu=(region@desc)/Rsum[:,None]
        quality=gpu(q[:,0])
        T=total/nr
        B=normalize(mu)@normalize(desc).T
        B=B.clamp(-1,1)
        mean=mu.norm(dim=1)
        outputs[str(i)]=np.rint(A[:,active].cpu().numpy()*255).astype('u1')
        outputs['q'+str(i)]=q[active.cpu().numpy()]
        outputs['v'+str(i)]=T.cpu().numpy()
    outputs['idx']=c.astype('<u2');outputs['F']=desc.cpu().numpy()
    with path.with_suffix('.part').open('wb')as f:np.savez(f,**outputs)
    path.with_suffix('.part').replace(path)
    print(sc,t,round(time.monotonic()-start,2),path.stat().st_size//2**20,round(torch.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.30)
    for t in sys.argv[1:] or ('dinov3','radio','sam1','sam2'):
        for sc in plan:compress(sc,t)
