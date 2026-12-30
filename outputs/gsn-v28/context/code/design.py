"""Two disjoint camera groups. Learn how rapidly a prompt loses feature correlation in space."""
from pathlib import Path
import sys
sys.path.insert(1,str(Path(__file__).resolve().parents[2]/"code"))
from common import *
import torch as t
import ctypes as C
from scipy.sparse import csr_matrix
lib=C.CDLL(str(Z/'work/current.so'))
ptr=C.c_void_p;integer=C.c_int
lib.calculate.argtypes=[ptr,integer,ptr,ptr,ptr,integer,ptr,ptr,integer,integer,ptr,ptr]
lib.calculate.restype=integer
A=0x5555;H=0x2aaa;ALL=A|H
def cuda(x):return t.as_tensor(x,device='cuda').contiguous()
def unit(x):return x/t.linalg.vector_norm(x,dim=-1,keepdim=True).clamp_min(1.e-12)
def zonal(x,g,i,j):
    ray=unit(x[j]-x[i])
    stencil=unit(x[g[i]]-x[i,None])
    w=(1+(stencil*ray[:,None]).sum(-1).clamp(-1,1))**3
    return w/w.sum(-1,keepdim=True).clamp_min(1.e-18)
def design(s):
    tag,raw,tab,flags,best,g0,hashes,loadms=load(s)
    with np.load(D/f'graph/{tag}.npz')as a:q,anchors=map(cuda,(a['q'],a['a']))
    x0=xyz_of(s,'sam2');x,g=cuda(x0),cuda(g0)
    meta=read(Z/'metrics/inputs.json')[s]
    assert hashes==meta['tokens'] and sha(x0)==meta['xyz'] and sha(tab)==meta['grid'] and sha(g0)==meta['graph']
    tokens,obs,bits=map(cuda,(raw,tab,flags))
    choice={m:cuda(best(m))for m in [A,H,ALL]}
    def d(left,right,mask):
        dest=t.empty(right.shape,device='cuda',dtype=t.float32)
        right=right.int().contiguous()
        if left is not None:left=left.int().contiguous()
        nr=right.numel()//(len(left)if left is not None else len(x))
        ok=lib.calculate(tokens.data_ptr(),256,obs.data_ptr(),bits.data_ptr(),choice[mask].data_ptr(),mask,
           left.data_ptr()if left is not None else None,right.data_ptr(),nr,right.numel(),dest.data_ptr(),t.cuda.current_stream().cuda_stream)
        assert ok==0
        return dest
    a=anchors[:,0].contiguous()
    def length(i,j):return t.linalg.vector_norm(x[i]-x[j],dim=-1).clamp_min(1.e-12)
    rng=np.random.default_rng(280252)
    def rand(*shape):return cuda(rng.random(shape,dtype='f4'))
    probe=np.load(Z/f'work/{s}.npy')
    assert sha(probe)==read(Z/'metrics/stencil.json')[s]['indices']
    pilot=cuda(probe)
    n=len(x)
    # Use all reciprocal physical edges, without multiplying the conductance on ties.
    adj=csr_matrix((np.where(np.tile(np.arange(16),n)<12,2,1).astype('u1'),g0.ravel(),np.arange(n+1,dtype='i4')*16),shape=(n,n))
    adj=adj.maximum(adj.T).tocsr();adj.sort_indices()
    idx=cuda(adj.indices);row=cuda(np.repeat(np.arange(n,dtype='i4'),np.diff(adj.indptr)))
    # Each observed sensor samples five physical scales. Only squared differences enter
    # the neuron, not an interpolated, projected, filtered, clustered or renormalized token.
    distance=t.empty((n,5),device='cuda')
    for i in t.arange(n,device='cuda').split(32768):
        distance[i]=length(i[:,None,None],pilot[i]).log().mean(2)
    centre=distance[:,2].double().mean()
    # A shuffled physical correspondence estimates the decorrelated feature energy, in raw units.
    control=q[cuda(rng.permutation(len(q)).astype('i4'))]
    def null(mask):
        v=d(q,control,mask)
        return v[(v>=0)&(q!=control)&(t.arange(len(q),device='cuda')%5!=0)].double().square().mean()
    et,ey,ef=[null(k) for k in (A,H,ALL)]
    def profile(mask,energy):
        z=d(None,pilot,mask)
        valid=z>=0
        e=t.where(valid,z.square(),0.).sum(2)/valid.sum(2).clamp_min(1)/energy
        return t.cat([t.ones((n,1),device='cuda'),t.where(valid.any(2),1.-e,0.),distance-centre],1)
    phi=profile(A,et)
    here=d(q,a,A);held=d(q,a,H)
    edge=d(None,g,A);other=d(None,g,H)
    # Arrival schedule depends on geometry and independent thinning, never on held feature order.
    # Exercise both arcs of the symmetric graph. A physical seed pair supplies a prefix.
    sel=t.full((n,),-1,dtype=t.int32,device='cuda')
    sel[q]=t.arange(len(q),dtype=t.int32,device='cuda')
    selected=t.where(sel[row]>=0)[0]
    i=idx[selected];j=row[selected];at=sel[j];s_id=a[at]
    radius=length(q,a)
    lead=radius[at]-length(i,s_id)
    local=length(q,g[q,6])
    ok=(bits[i]&A>0)&(lead>0)&(rand(len(i))>rand(len(q))[at])
    i,j,at,lead=[v[ok]for v in (i,j,at,lead)]
    arrival=(lead/local[at]+rand(len(i))).floor().clamp(0,6)
    first=t.full((len(q),),99.,device='cuda')
    first.scatter_reduce_(0,at.long(),arrival,reduce='amin')
    age=(arrival-first[at]).long()
    valid=(here>=0)&(held>=0)&(first<99)
    separation=t.arange(len(q),device='cuda')%5==0
    def split(test):
        sel=t.where(valid&(separation==test))[0]
        pos=t.full((len(q),),-1,dtype=t.int32,device='cuda')
        pos[sel]=t.arange(len(sel),device='cuda',dtype=t.int32)
        use=pos[at]>=0
        sender,rx,k=i[use],j[use],pos[at[use]].long()
        z=edge[q[sel]];h=other[q[sel]]
        pair=(h>=0)&(h.roll(1,1)>=0)&(h!=h.roll(1,1))&(z>=0)&(z.roll(1,1)>=0)
        ring=((z.roll(1,1)-z)*t.sign(h.roll(1,1)-h))[pair]
        ds=d(a[sel][k],sender,A);link=d(sender,rx,A)
        assert min(ds.min(),link.min())>=0
        return dict(ring=ring.double(),xq=phi[q[sel]].double(),xs=phi[a[sel]].double(),
            z=here[sel].double().square()/et,r=radius[sel].double().log()-centre,
            u=ds.double().square()/et,k=k,lag=age[use],dx=length(sender,rx).double().log()-centre,
            w=link.double(),near=edge[sender].double(),angle=zonal(x,g,sender,rx).double(),
            # Unclipped regression targets. No binary mask, fitting to another
            # segmenter, object grouping, instance label, membership or radius oracle.
            y=held[sel].double().square()/ey,query=sha(q[sel].cpu().numpy()))
    train,hold=split(False),split(True)
    # Heteroskedastic regression. If independent cameras have equal noise variance,
    # a mean of k measurements has precision proportional to k.
    overlap=(bits[q]&bits[a]&H)
    n_meas=sum((overlap>>k)&1 for k in range(15)).clamp_min(1).double()
    for part,test in [(train,False),(hold,True)]:
        part['reps']=n_meas[valid&(separation==test)]
    assert len(hold['y'])>2000
    est=dict(n=n,positive=meta['positive'],load_ms=loadms,raw_dim=raw.shape[1],trainsha=train['query'],valsha=hold['query'],
             scene=s,teacher='sam2',xyz=sha(x0),tokens=hashes,lookup=sha(tab),graph=sha(g0),edges=int(len(idx)),
             energy=[float(k) for k in (et,ey,ef)],origin=float(centre))
    # All-view inputs below are used only when compiling the fitted neuron.
    compiler=(x,g,row,idx,cuda(adj.data),d(None,g,ALL),d(row,idx,ALL),profile(ALL,ef),adj.indptr)
    return train,hold,compiler,est
