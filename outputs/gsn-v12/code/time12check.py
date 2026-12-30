"""Re-fit each pulse head, verify data provenance, and test JS against the direct equations."""
from time12 import *
import subprocess

def check(spec):
    sc,t=spec
    model=DEST/f'{sc}_{t}.json'
    head=json.loads(model.read_text());meta=json.loads((PLY/sc/f'{t}.json').read_text())
    assert (sc,t,meta['n'])==(head['scene'],head['teacher'],head['n'])
    a=np.memmap(PLY/sc/f'{t}.ply',mode='r',offset=meta['header'],shape=(meta['n'],110),dtype='<f4')
    f=a[:,61:93].copy();xyz=a[:,:3].copy();adj=np.fromfile(ADJ/f'{sc}.adj','<u4').reshape(-1,12)
    assert digest(f)==head['feature_sha']==meta['feature_sha']
    assert digest(xyz)==head['xyz_sha'] and digest(adj)==head['adj_sha']
    X,M,y,k,q=trials(xyz,unit(f),adj,head['receivers'],np.random.default_rng(head['rng']))
    seen=k!=0
    trained=train(X[seen],M[seen],y[seen])
    assert np.allclose(trained,head['w'],atol=1.e-7,rtol=1.e-7)
    assert not len(np.intersect1d(q[seen],q[~seen]))
    assert digest(q[seen])==head['q_train_sha'] and digest(q[~seen])==head['q_hold_sha']
    X,M,y=X[~seen],M[~seen],y[~seen]
    assert digest(np.c_[X,M,y])==head['held_task_sha']
    w=np.array(head['w'])
    def readout(w):
        logits=compute(w,X,M);local=compute(w,X,M[:,:1])
        blocked=X@w[:3]+w[3]<=0
        return np.select([blocked,local>=0,logits>=0],[-1,1,2],default=0)
    record=np.c_[(X[:,1]+1)*.5,X[:,2],M,readout(w),readout(np.r_[w[:4],0]),
                 readout(np.r_[w[:4],1]),np.where(X[:,1]>=0,1.,-1.)]
    data=subprocess.check_output(['node',str(ROOT/'code/time12check.cjs'),str(model)],input=record.astype('<f8').tobytes())
    ret=json.loads(data)
    return dict(scene=sc,teacher=t,retrained_exact=np.array_equal(w,trained),max_abs=float(np.max(abs(w-trained))),**ret)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:
        rows=list(pool.map(check,[(s,t)for s in SCENES for t in TEACHERS]))
    summary=dict(heads=len(rows),exact=sum(int(r['retrained_exact'])for r in rows),
                 max_abs=max(r['max_abs']for r in rows),**{k:sum(r[k]for r in rows)for k in ['checked','events','queries']})
    print(summary)
    (ROOT/'metrics/time12_check.json').write_text(json.dumps(dict(summary=summary,details=rows),indent=2,default=bool)+'\n')
