"""Causal input to a local event. The seven withheld views supply only feature order."""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[2]/"code"))
from common import *
import torch as t
import ctypes as C
lib=C.CDLL(str(Z/'work/current.so'))
ptr=C.c_void_p;integer=C.c_int
lib.calculate.argtypes=[ptr,integer,ptr,ptr,ptr,integer,ptr,ptr,integer,integer,ptr,ptr]
lib.calculate.restype=integer
A=0x5555;H=0x2aaa;ALL=A|H
def cuda(x):return t.as_tensor(x,device='cuda').contiguous()
def unit(x):return x/t.linalg.vector_norm(x,dim=-1,keepdim=True).clamp_min(1.e-12)
def zonal(x,g,j):
    src=g[j]
    v=unit(x[j,None]-x[src])
    stencil=unit(x[g[src]]-x[src][:,:,None])
    w=(1+(stencil*v[:,:,None]).sum(-1).clamp(-1,1))**3
    return w/w.sum(-1,keepdim=True).clamp_min(1.e-18)
def future(x,g,q,seed,edges):
    # For each outgoing channel (near, long), choose the available synapse
    # with largest projection on the ray leading from seed to this receiver.
    lookup=t.full((len(x),),-1,device=x.device,dtype=t.int32)
    lookup[q]=t.arange(len(q),device=x.device,dtype=t.int32)
    remap=lookup[g.flatten()]
    edge=t.where((remap>=0)&(edges.flatten()>=0))[0];row=remap[edge].long();end=(edge//16).int()
    ray=x[q].double()-x[seed].double()
    forward=((x[end].double()-x[q[row]].double())*ray[row]).sum(-1)
    slot=2*row+((edge%16)>=12).long()
    peak=t.full((2*len(q),),-t.inf,device=x.device,dtype=t.float64)
    peak.scatter_reduce_(0,slot,forward,reduce="amax")
    chosen=forward==peak[slot]
    jj=t.full((2*len(q),),len(x),device=x.device,dtype=t.int32)
    jj.scatter_reduce_(0,slot[chosen],end[chosen],reduce="amin")
    jj=jj.reshape(-1,2)
    return jj.clamp_max(len(x)-1),jj<len(x)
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
        assert right.is_contiguous()and right.dtype==t.int32
        assert left is None or (left.is_contiguous()and left.dtype==t.int32)
        nr=right.numel()//(len(left)if left is not None else len(x))
        ok=lib.calculate(tokens.data_ptr(),256,obs.data_ptr(),bits.data_ptr(),choice[mask].data_ptr(),mask,
           left.data_ptr()if left is not None else None,right.data_ptr(),nr,right.numel(),dest.data_ptr(),t.cuda.current_stream().cuda_stream)
        assert ok==0
        return dest
    a,c=anchors[:,0].contiguous(),anchors[:,1].contiguous()
    src=g[q];edges=d(None,g,A)
    successor,available=future(x,g,q,a,edges)
    peek=d(a,successor,A)
    slots=available&(peek>=0)
    # Labels. When tokens coincide and the comparison ties it is uninformative.
    here=d(q,anchors,H)
    sa=d(a,successor,H);sc=d(c,successor,H)
    ok=slots&(sa>=0)&(sc>=0)&(sa!=sc)&(successor!=a[:,None])&(successor!=c[:,None])
    yR=(ok&(sa<sc)).any(1)
    yM=here[:,0]<here[:,1]
    # All quantities below use only even training cameras until compilation.
    seed=d(a,src,A)
    rawd=d(q,anchors,A)
    valid=(here.amin(1)>=0)&(here[:,0]!=here[:,1])&(rawd[:,0]>=0)&ok.any(1)
    other=cuda(np.load(D/f'graph/{tag}_rivals.npy'))
    rival=d(None,other,A)
    length=t.linalg.vector_norm(x[:,None]-x[other],dim=-1)
    rng=np.random.default_rng(270272)
    def rand(*shape):return cuda(rng.random(shape,dtype='f4'))
    reach=t.linalg.vector_norm(x[q]-x[a],dim=1)[:,None]-t.linalg.vector_norm(x[src]-x[a,None],dim=-1)
    local=t.linalg.vector_norm(x[src[:,6]]-x[q],dim=1).clamp_min(1.e-12)
    live=(reach>0)&(seed>=0)&(edges[q]>=0)&(rand(*src.shape)>rand(len(q),1))
    age=(reach/local[:,None]+rand(*src.shape)).floor().clamp(0,6)
    lag=t.where(live,age-t.where(live,age,99).amin(1)[:,None],0)
    ids=t.where(valid&live.any(1))[0];ids=ids[cuda(rng.permutation(len(ids)).astype('i4'))]
    val=ids[::5];train=ids[t.arange(len(ids),device='cuda')%5!=0]
    assert len(val)>1000
    heldedge=d(q,src,H)
    def basis(j,s):
        r=t.linalg.vector_norm(x[j]-x[s],dim=-1).double().clamp_min(1e-12)[:,None]
        L=length[j].double().clamp_min(1e-12)
        return t.log(2*r*L/(r*r+L*L)),rival[j].double()
    def part(ix):
        j=q[ix];neighbor=g[j];on=live[ix];source=neighbor[on]
        h=heldedge[ix];z=edges[j]
        valid=(h>=0)&(h.roll(1,1)>=0)&(h!=h.roll(1,1))&(z>=0)&(z.roll(1,1)>=0)
        # Supervise edge ranking using unseen camera order, never an instance ID.
        pair=((z.roll(1,1)-z)*t.sign(h.roll(1,1)-h))[valid]
        return dict(y=t.stack([yR[ix],yM[ix]],1).double(),ring=pair.double(),
            z=edges[j].double(),angle=zonal(x,g,j)[on].double(),near=edges[source].double(),
            on=on,delay=lag[ix].long(),u=seed[ix][on].double(),source=basis(source,a[ix,None].expand_as(neighbor)[on]),
            peek=peek[ix].double(),slots=slots[ix],
            future=basis(successor[ix].flatten(),a[ix,None].expand(-1,2).flatten()),
            ds=rawd[ix,0].double(),cond=basis(j,a[ix]),reverse=basis(a[ix],j),query=sha(j.cpu().numpy()))
    dev,hold=part(train),part(val)
    # All-view compilation quantities are returned separately, never part of the loss.
    compiler=(x,g,d(None,g,ALL),t.cat([x,d(None,other,ALL),length],dim=1).cpu().numpy())
    est=dict(n=len(g),positive=meta['positive'],load_ms=loadms,raw_dim=raw.shape[1],trainsha=dev['query'],valsha=hold['query'],
             scene=s,teacher='sam2',xyz=sha(x0),tokens=hashes,lookup=sha(tab),graph=sha(g0),outgoing=sha(successor.cpu().numpy()))
    return dev,hold,compiler,est
