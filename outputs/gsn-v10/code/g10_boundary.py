"""Conditional likelihood of a closed region boundary, using only geometry and this teacher.
Re-estimate the active branch of the six-level hierarchy from visible 3-D neighbors.
"""
from g10_common import *
def go(sc,t,kind='boundary',measure=None):
    from scipy.sparse import csr_matrix
    p=TMP/'net'/sc
    branch='curve' if measure=='localedges' else 'repeat'
    coherence=np.load(p/f'{t}_{branch}_scores.npy')
    with np.load(p/'geo.npz')as a:c=a['c'];adj=a['adj']
    layer=t+'_localedges' if measure=='localedges' else t
    with np.load(p/f'{layer}.npz')as a:arr={k:a[k] for k in a.files}
    if kind in ('locedge','locbias'):
        from r10_pack import field
        f=field(sc,t,len(adj))
    else:
        _,a=E.restore(sc,t)
        f=np.ascontiguousarray(a[:,61:93])
        assert sha(f)==E.receipt(sc,t)['feature_sha256']
    _,a=E.restore(sc,'rgb')
    xyz=a[:,:3].copy();rgb=np.clip(.28209479*a[:,6:9]+.5,0,1)
    del a
    n=len(xyz)
    weight=np.empty(adj.shape,'f4')
    if kind in ('locedge','locbias'):
        df,dc=np.empty_like(weight),np.empty_like(weight)
    for lo in range(0,n,16384):
        r=slice(lo,lo+16384);j=adj[r]
        def d2(x):return np.sum((x[r,None]-x[j])**2,axis=-1)
        geom=d2(xyz)
        # Inverse covariance of a local sampling cell, normalized by median neighbor distance.
        x=geom/np.maximum(geom[:,5,None],1.e-10)
        dist=d2(f);color=d2(rgb)
        if kind in ('locedge','locbias'):
            weight[r]=np.log1p(x)
            df[r],dc[r]=dist,color
            continue
        weight[r]=(np.log1p(dist/max(1.e-8,np.median(dist)))+np.log1p(color/max(1.e-8,np.median(color)))+np.log1p(x))
    if kind in ('locedge','locbias'):
        # Scale once on the entire graph. Invariant to chunking and arbitrary point order.
        weight+=np.log1p(df/max(1.e-8,np.median(df)))
        weight+=np.log1p(dc/max(1.e-8,np.median(dc)))
        del df,dc
    # Use the observed geometric adjacency only; each directed edge is assigned once.
    src=np.repeat(np.arange(n,dtype='i4'),adj.shape[1]);dst=adj.ravel()
    size=len(arr['quality0'])-1
    label=arr['label'];info=[];scores=[]
    for v in range(15):
        D=arr[f'dict{v}']
        prev=D[:,:2].copy().view('u2').ravel()
        bits=np.unpackbits(D[:,2:],axis=1)
        h=np.nonzero(bits)[1].reshape(-1,6)
        j=np.flatnonzero(label[v]);leaf=label[v,j];w=c[v,j].astype('f4')/255.
        group=csr_matrix((w,(leaf,np.arange(len(j)))),shape=(len(D),len(j)))
        inc=csr_matrix(bits.T,dtype='f4')
        F=inc@(group@f[j]);norm=inc@(group@np.ones(len(j),'f4'));diag=inc@(group@w)
        sim=((np.square(F).sum(1)-diag)/np.maximum(1.e-6,norm*norm-diag)).clip(0.,1.)
        if kind=='locbias':
            # For a locally centred field, use a nonnegative affine angular kernel.
            # This equals the average pairwise inner product of [1,f]/sqrt(2).
            den=norm*norm-diag
            cosine=(np.square(F).sum(1)-diag)/np.maximum(1.e-6,den)
            sim=np.where(den>1.e-6,(1+cosine.clip(-1.,1.))/2,0.)
        # Contrast at the boundary versus interior, conditional on both endpoints observed.
        both=(label[v][src]!=0)&(label[v][dst]!=0)
        x=src[both];y=dst[both]
        a,bx=label[v,x]-1,label[v,y]-1
        cc=np.minimum(c[v,x],c[v,y]).astype('f4')/255.
        dist=weight.ravel()[both]
        inner=np.zeros(size);out=np.zeros(size);wi=np.zeros(size);wo=np.zeros(size)
        for k in range(6):
            u=h[a,k];same=u==h[bx,k]
            def agg(v):return np.bincount(u,weights=v,minlength=size)
            wi+=agg(cc*same);wo+=agg(cc*~same)
            inner+=agg(cc*dist*same);out+=agg(cc*dist*~same)
        base=(inner.sum()+out.sum())/(wi.sum()+wo.sum())
        # One mean edge from the whole frame stabilizes observations lacking neighbors.
        ri=(inner+base)/(wi+1)
        ro=(out+base)/(wo+1)
        score=coherence[v]*sim*ro/np.maximum(ri,1.e-8)
        scores.append(np.sqrt(score*coherence[v]*sim))
        values=score[h];chosen=prev.copy();top=values.max(1)>0
        chosen[1:][top]=h[np.arange(len(h)),values.argmax(1)][top]+1
        D[:,:2]=chosen.view('u1').reshape(-1,2)
        info.append(dict(view=b.plan[sc]['train'][v],score=sha(score),winner=sha(chosen)))
    if measure is not None:return arr,np.stack(scores)
    proof(sc,t+'_'+kind,dict(scene=sc,teacher=t,items=info,feature_sha=sha(f)))
    save_npz(p/f'{t}_{kind}.npz',**arr)
    print(sc,t,flush=True)
if __name__=='__main__':
    for sc in SC:go(sc,sys.argv[1],*sys.argv[2:])
