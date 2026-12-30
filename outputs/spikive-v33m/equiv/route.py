"""Forward the real three 256→256→256→32 SAM2.1 heads on paths of a fixed directed physical graph.
This is a constructive extension with source-addressed channels, signed afferents and delay correction.
Does NOT claim those channels or parameters are present in the deployed V33 model.
"""
import os,hashlib,csv,json,math
from pathlib import Path
import numpy as np
import torch as t
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components,breadth_first_order,dijkstra
from unroll import x,dst,n,meta,root,sha,hd,table
t.set_num_threads(1)
ref=json.loads((root/'tokens.json').read_text())
assert hd(Path(ref['network']))==ref['checkpoint']
weights=t.load(ref['network'],map_location='cpu',mmap=True,weights_only=True)['model']
with np.load(root/'tokens.npz') as T:
    assert ref['inputs']==sha(T['u'])
    u=T['u'].astype('f8');native=T['native'].astype('f8')
assert u.shape==(16,3,256) and np.max(np.abs(u))<=16
def mlp(k):
    assert k in (1,2,3)
    layers=[]
    for j in range(3):
        prefix=f'sam_mask_decoder.output_hypernetworks_mlps.{k}.layers.{j}.'
        W,b=[weights[prefix+r].numpy().astype('f8') for r in ('weight','bias')]
        assert W.shape==((256,256) if j<2 else (32,256)) and b.shape==(W.shape[0],)
        layers.append((W,b))
    return layers
def nodes():
    full=csr_matrix((np.ones(dst.size,'u1'),dst.ravel().copy(),np.arange(0,dst.size+1,16,dtype='i4')),(n,n))
    seed=meta['cases'][0]['seed']
    near=breadth_first_order(full,seed,directed=True,return_predecessors=False)[:1200]
    local=full[near][:,near]
    _,c=connected_components(local,directed=True,connection='strong')
    sub=near[c==c[0]]
    assert len(sub)>=800
    graph=full[sub][:,sub].tocsr()
    graph.sort_indices()
    # Fixed embedding. No route or output dependent weight selection.
    rng=np.random.default_rng(331092)
    idx=rng.permutation(len(sub))[:800]
    groups=np.split(idx,[256,512,768])
    return sub,graph,groups
def plan_route(j,G,S,T):
    d,pred=dijkstra(G,directed=True,indices=S,unweighted=True,return_predecessors=True)
    assert np.isfinite(d).all()
    d=d.astype(np.int32); paths=d[:,T];assert paths.min()>=1
    needed=np.zeros_like(d,bool);needed[:,T]=True
    hops=int(paths.max()); schedule=[];counts=np.zeros(G.shape[0],dtype='i4')
    for h in range(hops,0,-1):
        src,child=np.nonzero(needed&(d==h))
        par=pred[src,child]
        assert np.all(np.asarray(G[par,child]).ravel()>0) and np.all(d[src,par]+1==h)
        needed[src,par]=1;counts+=np.bincount(child,minlength=len(counts)).astype('i4')
        schedule.append((src,par,child))
    assert all(needed[k,s] for k,s in enumerate(S))
    schedule.reverse()
    packet_count=int(sum(len(e[0]) for e in schedule))
    direct=paths==1
    return dict(j=j,G=G,S=S,T=T,paths=paths,transfers=schedule,direct=direct,
        summary=dict(layer=j,input=len(S),output=len(T),targets=int(paths.size),onehop=int(direct.sum()),
        diameter=hops,mean_hops=float(paths.mean()),routes=packet_count,
        saved_transmissions=int(paths.sum()-packet_count),peak_channel_load=int(counts.max()),active_nodes=int((counts>0).sum())))
def route(plan,signal):
    # signal [B,S] contains the local spike timestamp, one per source. Dispatch by graph edges only.
    # The 3-D array below intentionally counts source lanes sharing the same physical receiver.
    S,T,G=plan['S'],plan['T'],plan['G']
    buf=np.full((len(S),G.shape[0],len(signal)),np.nan,dtype='f8')
    buf[np.arange(len(S)),S]=signal.T
    for source,parent,child in plan['transfers']:
        assert np.isfinite(buf[source,parent]).all()
        buf[source,child]=buf[source,parent]+1.
    packet=buf[:,T,:].transpose(2,1,0)
    assert np.isfinite(packet).all()
    return packet
def exact(inputs,layers):
    X=inputs
    for i,(W,b) in enumerate(layers):
        X=X@W.T+b
        if i!=2:X=X.clip(0)
    return X
def evaluate(inputs,layers,plans,mode,quant=None):
    X=inputs;cost=[];bounds=np.full(256,16.,dtype='f8')
    for j,((W,b),p) in enumerate(zip(layers,plans)):
        # A power-of-two upper bound shared across a layer, fixed for this input domain.
        shift=2.**math.ceil(math.log2(max(1.,float(bounds.max()))))
        assert np.max(np.abs(X))<=shift+1e-9
        if mode=='direct':
            y=X@(W*p['direct'].T).T+b
        elif mode=='positive':
            y=X@np.maximum(W,0.).T+b
        else:
            encoded=shift-X
            if quant:encoded=np.rint(encoded*quant)/quant
            assert encoded.min()>=-1.e-9
            packet=route(p,encoded)
            length=p['paths'].T
            assert np.max(np.abs((packet-length)-encoded[:,None,:]))<1.e-9
            offset=shift+(length if mode!='no_delay_correction' else 0.)
            # Per-receiver signed integration and one local offset, independent of the input token.
            y=-np.einsum('bos,os->bo',packet,W)+(b+(W*offset).sum(1))
        q=0.5/quant if quant else 0.
        nxt=(np.abs(W)@(bounds+q))+np.abs(b)
        if mode=='no_delay_correction':nxt+=(np.abs(W)*p['paths'].T).sum(1)
        cost.append(dict(layer=j,shift=shift,min_activation=float(X.min()),max_activation=float(X.max())))
        bounds=nxt;X=y.clip(0.) if j<2 else y
    return X,cost
def main():
    sub,G,groups=nodes()
    plans=[plan_route(j,G,S,T) for j,(S,T) in enumerate(zip(groups,groups[1:]))]
    topo=dict(nodes=len(sub),edges=G.nnz,assigned=800,anchors=len(u),summary=[p['summary']for p in plans],
        graph_sha=sha(dst),sub_sha=sha(sub),slots_sha=sha(np.concatenate(groups)))
    print(topo,flush=True)
    np.savez_compressed(root/'embedding.npz',nodes=sub,slots=np.concatenate(groups),d0=plans[0]['paths'],d1=plans[1]['paths'],d2=plans[2]['paths'])
    rows=[];detail=[];costs=[];lproof=[]
    for h in range(1,4):
        X=u[:,h-1];params=mlp(h)
        reference=exact(X,params);live=native[:,h-1]
        lproof.append(dict(head=h,nonzero=sum(int((W!=0.).sum()) for W,b in params),
                       negative=sum(int((W<0.).sum()) for W,b in params),
                       fp32_vs_fp64=float(np.abs(reference-live).max())))
        for mode,rate in [('direct',0),('positive',0),('no_delay_correction',0),('absolute_phase',0)]+[('discrete',r)for r in (4,16,64,256,4096)]:
            pred,cost=evaluate(X,params,plans,mode,rate)
            assert np.isfinite(pred).all()
            if mode=='absolute_phase':
                assert np.max(np.abs(pred-reference))<1e-8
                assert np.max(np.abs(pred-live))<1e-4
            errors=pred-reference
            norms=np.linalg.norm(reference,axis=1)
            cosine=(reference*pred).sum(1)/(np.maximum(1e-15,np.linalg.norm(pred,axis=1))*norms)
            for c in cost:costs.append(dict(head=h,mode=mode,per_unit=rate,**c))
            for j,(err,truth) in enumerate(zip(errors,reference)):
                detail.append(dict(head=h,sample=j,mode=mode,per_unit=rate,maxerr=float(np.abs(err).max()),
                       err2=float(err@err),scale2=float(truth@truth),cosine=float(cosine[j]),sign=int((np.sign(pred[j])!=np.sign(truth)).sum())))
            rows.append(dict(head=h,mode=mode,per_unit=rate,max_abs=float(np.max(np.abs(errors))),
                      to_native_fp32=float(np.max(np.abs(pred-live))),relative_L2=float(np.linalg.norm(errors)/np.linalg.norm(reference)),
                      mean_cosine=float(np.mean(cosine)),wrong_sign=int((np.sign(pred)!=np.sign(reference)).sum())))
        print('head',h,rows[-6],flush=True)
    table(rows,'heads.csv');table(detail,'vectors.csv');table(costs,'timing.csv')
    topo['head_merits']=lproof
    (root/'routes.json').write_text(json.dumps(topo,indent=1)+'\n')
if __name__=='__main__': main()

