"""Predict local edges by affinity and repeated independent segmentations, holding out
the camera whose candidate is being scored. Only training images and local teacher fields.
"""
from g10_common import *
from r10_pack import field
from scipy.sparse import csr_matrix

def score(sc,t):
    folder=TMP/'net'/sc
    with np.load(folder/'geo.npz') as data:adj=data['adj'];c=data['c']
    f=field(sc,t,len(adj))
    with np.load(folder/f'{t}.npz')as data: a={k:data[k]for k in data.files}
    coherence=np.load(folder/f'{t}_repeat_scores.npy')
    hierarchy=[]
    for v in range(15):
        bits=np.unpackbits(a[f'dict{v}'][:,2:],axis=1)
        hierarchy.append(np.vstack([np.full((1,6),-1,'i4'),np.nonzero(bits)[1].reshape(-1,6)]).astype('i4'))
    dist=np.empty_like(adj,dtype='f4')
    for lo in range(0,len(f),8192):
        s=slice(lo,lo+8192)
        dist[s]=np.square(f[s,None]-f[adj[s]]).sum(2)
    sd=np.sqrt(np.maximum(1.e-8,np.median(dist,axis=1)))
    pf=1/(1+dist/(sd[adj]*sd[:,None]))
    del sd,dist
    prob=pf.ravel().copy();mass=np.ones_like(prob)
    src=np.repeat(np.arange(len(adj),dtype='i4'),adj.shape[1]);dst=adj.ravel()
    def visible(v):
        lv=a['label'][v]
        k=np.flatnonzero((lv[src]!=0)&(lv[dst]!=0))
        x=src[k];y=dst[k]
        h=hierarchy[v][lv[x]]
        agree=h==hierarchy[v][lv[y]]
        w=np.minimum(c[v,x],c[v,y]).astype('f4')/255.
        return k,h,agree,w
    # Fraction of levels supporting each edge, per training camera.
    for v in range(15):
        k,h,agree,w=visible(v)
        prob[k]+=agree.mean(1,dtype='f4')*w
        mass[k]+=w
    info=[]
    for v in range(15):
        k,h,agree,w=visible(v)
        # Remove the whole ray before estimating cut probabilities on that ray.
        q=(prob[k]-agree.mean(1,dtype='f4')*w)/(mass[k]-w)
        post=np.sqrt(q*pf.ravel()[k])
        D=a[f'dict{v}']
        old=D[:,:2].copy().view('u2').ravel()
        labels=a['label'][v];j=np.flatnonzero(labels);weight=c[v,j].astype('f4')/255.
        group=csr_matrix((weight,(labels[j],np.arange(len(j)))),shape=(len(D),len(j)))
        inc=csr_matrix(np.unpackbits(D[:,2:],axis=1).T,dtype='f4')
        F=inc@(group@f[j]);norm=inc@(group@np.ones(len(j),'f4'));diag=inc@(group@weight)
        sim=((np.square(F).sum(1)-diag)/np.maximum(1.e-6,norm*norm-diag)).clip(0.,1.)
        size=len(sim)
        pos=np.ones(size);neg=np.ones(size);same=pos*.5;cut=neg*.5
        for i in range(6):
            def accum(val):return np.bincount(h[:,i],weights=val,minlength=size)
            inside=w*agree[:,i];outside=w-inside
            pos+=accum(inside);neg+=accum(outside)
            same+=accum(inside*post);cut+=accum(outside*(1-post))
        # Factorized estimate of a self-consistent interior AND a stable external boundary.
        phi=(same/pos)*(cut/neg)
        values=coherence[v]*sim*phi
        branches=hierarchy[v][1:]
        y=values[branches]
        ok=y.max(1)>0
        chosen=old.copy()
        chosen[1:][ok]=branches[np.arange(len(y)),y.argmax(1)][ok]+1
        D[:,:2]=chosen.view('u1').reshape(-1,2)
        info.append(dict(view=b.plan[sc]['train'][v],score=sha(values),winner=sha(chosen),
                         mean_in=float(np.mean(same/pos)),mean_out=float(np.mean(cut/neg))))
    proof(sc,t+'_flow',dict(scene=sc,teacher=t,items=info,feature_sha=sha(f),local=sha(pf)))
    save_npz(folder/f'{t}_flow.npz',**a)
    print(sc,t,'flow',flush=True)
if __name__=='__main__':
    for sc in SC:score(sc,sys.argv[1])
