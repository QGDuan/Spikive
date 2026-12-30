"""A controlled multiplicity stress test, not an alternative training recipe.

Replay the exact chosen branch for every warm query. Independently duplicate the
outgoing weak inputs of ten percent of source neurons. No extra observations or
features. This probes correlated transmission, not the photometric effect of
splitting a Gaussian. Control: merge exact replicas without disturbing order.
"""
from stage5 import SCENES,OUT
from scalebatch import load_aligned
from perf5 import source,save
import numpy as np,sys
M=OUT/'metrics'
def stress(graph,duplicate):
    n=int(graph[0]);r=graph[2:n+3];e=graph[n+3:]
    assert len(e)==r[-1] and len(e)==int(graph[1])
    # Count exact repeated directed destinations in the real graph, including
    # non-consecutive ones, independently of the size of the current.
    src=np.repeat(np.arange(n,dtype='u4'),np.diff(r))
    order=src.astype('u8')<<20|(e>>12)
    order.sort()
    real=np.sum(order[1:]==order[:-1])
    del order
    add=duplicate[src]&((e&4095)<4095)
    add_n=np.r_[0,np.cumsum(add,dtype='u4')][r]
    prefix=np.asarray([n,len(e)+int(add_n[-1])],'u4')
    perturbed=np.r_[prefix,r+add_n,np.repeat(e,add.astype('i4')+1)]
    # Rescind only the inserted duplicates; must restore all data bitwise.
    taken=np.cumsum(1+add.astype('i4'))-1
    assert np.array_equal(perturbed[n+3:][taken],e)
    assert np.array_equal(perturbed[2:n+3]-add_n,r)
    assert perturbed.dtype==np.uint32
    return perturbed,int(real),int(add_n[-1])
def experiment(sc):
    p,_=load_aligned(sc,archive=True)
    rows=[r for r in source(M/f'aligned_{sc}.csv')if r['method']=='aligned' and int(r['seed'])>=0]
    chosen=np.zeros(p.n,bool);chosen[np.random.default_rng(641).choice(p.n,p.n//10,replace=False)]=1
    trial=[]
    for branch,graph in enumerate((p.graph,p.remote)):
        altered,real,added=stress(graph,chosen)
        print(sc,branch,len(graph)-p.n-3,'duplicate actual',real,'extra',added,flush=True)
        src=p.head[branch]
        for z in rows:
            if int(z['second'])!=branch:continue
            s=int(z['seed']);a,ends,_=p.branch(s,bool(branch))
            assert len(a)==int(z['n'])
            try:
                p.head[branch]=(altered.ctypes.data,*src[1:])
                b,after,_=p.branch(s,bool(branch))
            finally:p.head[branch]=src
            overlap=len(np.intersect1d(a,b,assume_unique=True))
            trial.append(dict(scene=sc,idx=z['idx'],direction=z['direction'],click=z['click'],seed=s,
                 branch=branch,real_repeated=real,edges=len(graph)-p.n-3,injected=added,selected=len(a),
                 perturbed=len(b),added=len(b)-overlap,lost=len(a)-overlap,
                 jaccard=overlap/(len(a)+len(b)-overlap),waves=len(ends),after_waves=len(after),
                 order_unchanged=np.array_equal(a,b)and np.array_equal(ends,after)))
            if sc=='scan97':
                j=149028
                print('receiver',j,[(int(np.searchsorted(ep,np.flatnonzero(y==j)[0],side='right'))if j in y else None)for y,ep in ((a,ends),(b,after))])
    assert len(trial)==len(rows)
    return trial
if __name__=='__main__':
    rows=[]
    for sc in (SCENES if sys.argv[1:]==['all']else sys.argv[1:]):rows+=experiment(sc)
    print('queries',len(rows),'altered',sum(r['jaccard']<1 for r in rows),'J',np.mean([r['jaccard']for r in rows]))
    save(M/'repeat5.csv',rows)
