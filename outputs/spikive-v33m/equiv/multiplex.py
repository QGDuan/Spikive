"""Directly route source-specific phases through fewer concurrent relay channels.
The clock origin is reset per slot. Input activations and output accumulators persist across slots.
This measures traffic and arithmetic; it does not infer timing or energy on hardware.
"""
import route as r
import numpy as np
from unroll import table
def multiplex(plan,signal,W,b,shift,C):
    S,T,G=plan['S'],plan['T'],plan['G']
    B=len(signal)
    acc=np.zeros((B,len(T)),dtype='f8')+b
    # Static schedule picked only from physical routes and the number of available channels.
    grouped=[]
    for source,par,child in plan['transfers']:
        order=np.argsort(source,kind='stable')
        source=source[order];par=par[order];child=child[order]
        boundaries=np.searchsorted(source,np.arange(0,len(S)+1,C))
        grouped.append((source,par,child,boundaries))
    storage=np.empty((C,G.shape[0],B),'f8');transfers=0
    assert len(S)%C==0
    for slot in range(len(S)//C):
        start=slot*C;end=start+C
        storage.fill(np.nan)
        storage[np.arange(C),S[start:end]]=signal[:,start:end].T
        for source,par,child,cut in grouped:
            seg=slice(cut[slot],cut[slot+1])
            index=source[seg]-start
            assert np.isfinite(storage[index,par[seg]]).all()
            storage[index,child[seg]]=storage[index,par[seg]]+1
            transfers+=len(index)
        msg=storage[:,T,:].transpose(2,1,0)
        assert np.isfinite(msg).all()
        phase=shift+plan['paths'][start:end].T
        V=-W[:,start:end]
        acc+=np.einsum('bos,os->bo',msg,V)-(V*phase).sum(1)
    assert transfers==plan['summary']['routes']
    return acc
def run():
    nodes,g,groups=r.nodes()
    plans=[r.plan_route(j,g,S,T)for j,(S,T) in enumerate(zip(groups,groups[1:]))]
    packets=sum(p['summary']['routes'] for p in plans)
    rows=[]
    for C in (1,16,64,256):
        for head in (1,2,3):
            layers=r.mlp(head)
            x=r.u[:,head-1];oracle=r.exact(x,layers)
            bounds=np.full(256,16.,dtype='f8');slots=0
            for j,(w,b) in enumerate(layers):
                shift=2.**np.ceil(np.log2(max(1.,float(bounds.max()))))
                assert np.max(np.abs(x))<=shift
                x=multiplex(plans[j],shift-x,w,b,shift,C)
                slots+=w.shape[1]//C
                if j<2:x=x.clip(0.)
                bounds=np.abs(w)@bounds+np.abs(b)
            delta=x-oracle
            err=float(np.max(np.abs(delta)))
            assert err<1e-8
            rows.append(dict(channels=C,head=head,slots=slots,transfers=packets,maxerr=err,
                             relative_L2=float(np.linalg.norm(delta)/np.linalg.norm(oracle))))
        print(C,slots,packets,max(r['maxerr'] for r in rows[-3:]),flush=True)
    table(rows,'multiplex.csv')
if __name__=='__main__':run()

