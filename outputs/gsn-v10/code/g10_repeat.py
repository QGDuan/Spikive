"""Select hierarchy branches by adjusted geometric repeatability on the 15 training cameras.
Only the current backbone, the physical graph and visibility are used. No old mask or teacher."""
from g10_common import *
def fit(sc,t):
    base=TMP/f'net/{sc}'
    with np.load(base/'geo.npz')as a:c=a['c']
    with np.load(base/f'{t}.npz')as a:arr={k:a[k]for k in a.files}
    label=arr['label']
    masks=[];prev=[]
    for v in range(15):
        D=arr[f'dict{v}']
        prev.append(D[:,:2].copy().view('u2').ravel())
        bits=np.unpackbits(D[:,2:],axis=1)
        r,ids=np.nonzero(bits)
        assert np.all(bits[1:].sum(1)==6)
        masks.append(np.vstack((np.full((1,6),-1,'i4'),ids.reshape(-1,6).astype('i4'))))
    k=len(arr['quality0'])-1
    total=np.zeros((15,k),'f8');norm=np.zeros_like(total)
    # Draw from the projected Gaussians of each camera pair with the same fixed seed for all teachers.
    rg=np.random.default_rng(3100)
    for v in range(15):
        for w in range(v+1,15):
            j=np.flatnonzero((label[v]!=0)&(label[w]!=0))
            if len(j)>16384:j=rg.choice(j,16384,replace=False)
            if len(j)<2:continue
            a=masks[v][label[v,j]];other=masks[w][label[w,j]]
            weight=np.minimum(c[v,j],c[w,j]).astype('f8')/255.
            assert (a>=0).all()and (other>=0).all()
            cell=(a[:,:,None]*k+other[:,None,:]).reshape(-1)
            M=np.bincount(cell,weights=weight.repeat(36),minlength=k*k).reshape(k,k)
            A=M.sum(1)/6;B=M.sum(0)/6
            E=A[:,None]*B[None,:]/weight.sum()
            # Chance-corrected Dice, with one effective observation as the finite-sample regularizer.
            agreement=np.maximum(0,2*(M-E)/(A[:,None]+B[None,:]-2*E+1.))
            norm[v]+=A;norm[w]+=B
            total[v]+=A*agreement.max(1);total[w]+=B*agreement.max(0)
    scores=total/np.maximum(norm,1.e-12)
    info=[]
    for v in range(15):
        h=masks[v][1:]
        q=scores[v][h]
        best=h[np.arange(len(h)),q.argmax(1)]+1
        use=q.max(1)>0
        chosen=prev[v].copy();chosen[1:][use]=best[use]
        arr[f'dict{v}'][:,:2]=chosen.view('u1').reshape(-1,2)
        winner=chosen[label[v]]
        info.append(dict(view=b.plan[sc]['train'][v],change=(winner!=prev[v][label[v]]).mean(),
                         median=float(np.median(scores[v][winner[winner>0]-1])),winner=sha(winner)))
    proof(sc,t+'_repeat',dict(scene=sc,teacher=t,items=info,score_sha=sha(scores)))
    save_npz(base/f'{t}_repeat.npz',**arr)
    np.save(base/f'{t}_repeat_scores.npy',scores)
    print(sc,t,np.mean([v['change']for v in info]),time.time(),flush=True)
if __name__=='__main__':
    for sc in SC:fit(sc,sys.argv[1])
