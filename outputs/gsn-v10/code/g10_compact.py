"""Re-score backbone hierarchy using both replication and independent in-region semantic agreement."""
from g10_common import *
def go(sc,t,kind="compact"):
    from scipy.sparse import csr_matrix
    p=TMP/'net'/sc
    coherence=np.load(p/f'{t}_repeat_scores.npy')
    with np.load(p/'geo.npz')as a:c=a['c']
    with np.load(p/f'{t}.npz')as a:arr={k:a[k]for k in a.files}
    if kind=='locrep':
        from r10_pack import field
        f=field(sc,t,len(c[0]))
    else:
        _,a=E.restore(sc,t)
        f=np.ascontiguousarray(a[:,61:93]);del a
        assert sha(f)==E.receipt(sc,t)['feature_sha256']
    label=arr['label'];info=[]
    for v in range(15):
        D=arr[f'dict{v}']
        prev=D[:,:2].copy().view('u2').ravel()
        bits=np.unpackbits(D[:,2:],axis=1)
        r,ids=np.nonzero(bits)
        h=ids.reshape(-1,6)
        j=np.flatnonzero(label[v])
        w=c[v,j].astype('f4')/255.
        leaf=label[v,j]
        group=csr_matrix((w,(leaf,np.arange(len(j)))),shape=(len(D),len(j)))
        incidence=csr_matrix(bits.T,dtype='f4')
        F=incidence@(group@f[j])
        norm=incidence@(group@np.ones(len(j),'f4'))
        diag=incidence@(group@w)
        # Weighted average cosine of distinct observations, diagonal removed.
        sim=(np.square(F).sum(1)-diag)/np.maximum(1.e-6,norm*norm-diag)
        score=coherence[v]*sim.clip(0.,1.)
        vscore=score[h]
        chosen=prev.copy();top=vscore.max(1)>0
        chosen[1:][top]=h[np.arange(len(h)),vscore.argmax(1)][top]+1
        D[:,:2]=chosen.view('u1').reshape(-1,2)
        winner=chosen[leaf]
        info.append(dict(view=b.plan[sc]['train'][v],changed=float((winner!=prev[leaf]).mean()),
                         score=sha(score),winner=sha(winner)))
    proof(sc,t+'_'+kind,dict(scene=sc,teacher=t,items=info,feature_sha=sha(f)))
    save_npz(p/f'{t}_{kind}.npz',**arr)
    print(sc,t,np.mean([v['changed']for v in info]),flush=True)
if __name__=='__main__':
    for sc in SC:go(sc,sys.argv[1],*sys.argv[2:])
