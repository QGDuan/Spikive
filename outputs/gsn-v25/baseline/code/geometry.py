"""CPU audit of the locked V24 geometry adjacency against each final frozen PLY.
No graph is updated. The directed-closure counterfactual holds original codes fixed.
"""
from replay import D, A, P, T, S, X, sha, read, store, table
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
import numpy as np

def closure(codes,zero,g):
    covered=codes>0
    while True:
        todo=np.flatnonzero((zero>0)&~covered)
        take=todo[covered[g[todo]].any(1)]
        if not len(take):break
        covered[take]=True
    return covered

def one(key):
    s,t=key;tag=s+'_'+t
    m=read(P/s/(t+'.json'));n=m['n']
    x=np.memmap(P/s/(t+'.ply'),dtype='<f4',mode='r',offset=m['header'],shape=(n,110))[:,:3].copy()
    old=A/'models';meta=read(old/'links'/(tag+'.json'))
    g=np.fromfile(old/'adj'/f'{s}.adj','<u4').reshape(n,12)
    with np.load(old/'links'/(tag+'.npz'),allow_pickle=False) as z:c=z['codes']
    assert sha(g)==meta['adj'] and sha(x)==meta['xyz'] and sha(c)==meta['codes']
    group=np.zeros(n,'u1')
    for j,k,*_ in read(D/'pairs'/(tag+'.json')):group[j]=k
    covered=closure(c,group,g)
    assert np.array_equal((group>0)&~covered,group==2)
    x=x.astype('f8');tree=cKDTree(x);idx=np.arange(n)
    nearest=np.empty_like(g);outside=np.zeros(n,'u1');front=np.zeros(n,'u1')
    gaps=np.empty(n,'f8')
    for k in range(0,n,16384):
        i=idx[k:k+16384];d,neigh=tree.query(x[i],k=13,workers=1)
        slots=np.tile(np.arange(13),(len(i),1))
        slots[neigh==i[:,None]]=13
        rank=np.sort(slots,axis=1)[:,:12]
        query=np.take_along_axis(neigh,rank,axis=1)
        bound=np.take_along_axis(d,rank,axis=1)
        assert not np.any(query==i[:,None])
        nearest[i]=query
        actual=np.linalg.norm(x[g[i]]-x[i,None],axis=2)
        eps=64*np.finfo('f8').eps*np.maximum(bound[:,-1],1)
        outside[i]=(actual>bound[:,-1,None]+eps[:,None]).sum(1)
        front[i]=(actual[:,:4]>bound[:,3,None]+eps[:,None]).sum(1)
        gaps[i]=actual.max(1)-bound[:,-1]
    independent=X/'models/native/adj'/t/(s+'.adj')
    if independent.exists():assert sha(independent.read_bytes())==sha(nearest),tag
    reach=closure(c,group,nearest)
    fields=[]
    for cohort,take in [('all',idx),('stranded',idx[group==2]),('last_mile',idx[group==1])]:
        p=len(take);q=outside[take];r=front[take];y=gaps[take]
        fields.append(dict(scene=s,teacher=t,group=cohort,n=p,
          unequal_ids=int(np.any(np.sort(g[take])!=np.sort(nearest[take]),axis=1).sum()),
          outside12=int(np.count_nonzero(q)),outside12_edges=int(q.sum()),outside4=int(np.count_nonzero(r)),
          maximum_excess=float(y.max()) if p else None,lost_path=int(np.sum(covered[take]&~reach[take])),
          recovered_path=int(np.sum(~covered[take]&reach[take]&(group[take]>0))),
          exact_no_path=int(np.sum(~reach[take]&(group[take]>0)))))
    print(tag,flush=True)
    return fields,dict(scene=s,teacher=t,old_adj=sha(g),new_12nn=sha(nearest),xyz=meta['xyz'],native_checked=int(independent.exists()))

if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:data=list(p.map(one,[(s,t) for s in S for t in T]))
    rows=sum((a for a,b in data),[])
    table(D/'metrics/geometry-sha.csv',[b for a,b in data])
    table(D/'metrics/geometry.csv',rows)
    out=[]
    for scene in ['all']+S:
        for group in ('all','stranded','last_mile'):
            sel=[r for r in rows if (scene=='all' or r['scene']==scene) and r['group']==group]
            x={k:sum(r[k] for r in sel) for k in sel[0] if type(sel[0][k]) is int}
            out.append(dict(scene=scene,group=group,**x))
    table(D/'metrics/geometry-summary.csv',out)
    print(out[:3])
