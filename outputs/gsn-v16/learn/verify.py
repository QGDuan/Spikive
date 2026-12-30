"""Audit each learned field against its own model and train-only resampling lineage."""
from fit import *
import csv
def verify(folder):
    rows=[]
    for s in SC:
        for t in MODELS:
            tag=s+'_'+t
            path=folder/tag
            d=read(path.with_suffix('.json'))
            obs,f,W,proof=load(s,t)
            for k,v in proof.items():assert d[k]==v,(tag,k)
            for k,h in d['files'].items():assert sha((L/k).read_bytes())==h,(tag,k)
            assert sha(path.with_suffix('.npz').read_bytes())==d['packed']
            with np.load(path.with_suffix('.npz'))as z:
                cd=z['codes'];w=z['gain']
                assert cd.dtype==np.uint16 and w.dtype==np.uint8 and cd.shape==(d['n'],) and w.shape==(K*K,)
                assert sha(cd)==d['idx'] and sha(w)==d['W']
            assert np.array_equal(cd==0,obs[:,0]==0)
            assert cd.max()<K
            assert d['changed_address']==np.count_nonzero(cd!=obs[:,0])>0
            assert d['changed_weight']==np.count_nonzero(w.reshape(K,K)!=W[0])>0
            trace=np.array([r['explained']for r in d['lloyd']])
            assert (np.diff(trace)>-1.e-5).all() and trace[-1]>trace[0]
            H=views(obs)
            _,rs,mass=projection(cd,H)
            # Siblings sum to a single mass, even if their channels differ.
            for h,M in zip(H,rs):
                assert np.allclose(h.sum(axis=1),1.)
                # Sparse products add at most one single-precision term per parent.
                residual=np.abs(np.asarray(M.sum(axis=1,dtype='f8')).ravel()-(mass>0))
                assert np.all(residual<=(mass+1)*np.finfo('f4').eps)
                assert M.getrow(0).nnz==0 and M.getcol(0).nnz==0
            assert np.array_equal(np.diag(w.reshape(K,K)),255*(mass>0))
            assert np.count_nonzero(w.reshape(K,K)[mass==0])==0
            assert np.count_nonzero(w.reshape(K,K)[:,mass==0])==0
            rows.append(dict(scene=s,model=t,parents=d['n'],children=d['n_dense'],valid=int((cd>0).sum()),
                             changed=d['changed_address'],changed_w=d['changed_weight'],active=int((mass>0).sum()),
                             objective_gain=trace[-1]-trace[0],feature=d['feature'],idx=d['idx'],W=d['W'],packed=d['packed']))
    with (L/'audit.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
    print('OK',len(rows),'models',dict((k,sum(r[k]for r in rows))for k in ['parents','valid','changed','changed_w']))
if __name__=='__main__':verify(L/'models')
