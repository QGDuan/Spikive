"""Estimate short- and long-range communication in the true point graph.
Every step runs on Gaussian IDs. Only the counts are pooled at the learned
addresses. No task prompt, class, mask, click or score enters this file.
"""
from scale13 import *
import ctypes as ct
lib=ct.CDLL(str(cache/'trace.so'))
fn=lib.launch;fn.argtypes=[ct.c_int]*2+[ct.c_void_p]*4+[ct.c_int,ct.c_void_p];fn.restype=ct.c_int
def mobility(meta,c):
    f,g=cloud(meta)
    x=to(g[:,:3]);dc=to(g[:,6:9]);F=normalize(to(f))
    z=to(g[:,54]).sigmoid()
    a=np.fromfile(cache/f"{meta['scene']}.adj",'<u4').reshape(-1,12).astype('i4')
    assert len(a)==len(c) and 0<=a.min()<=a.max()<len(a)
    j=to(a)
    idx=to(c.astype('i4'))
    # Estimate local scale from contact #4 of the saved adjacency.
    dist=(x[:,None]-x[j]).square().sum(-1)
    r=dist[:,3].sqrt().clamp_min(1.e-12)
    dist/=r[:,None]*r[j]
    da=torch.cat([(1-(F[s,None]*F[j[s]]).sum(-1)).clip(0,2)for s in torch.arange(len(j),device='cuda').split(32768)])
    db=(dc[:,None]-dc[j]).square().sum(-1)
    valid=(idx[:,None]>0)&(idx[j]>0)
    # Random null contacts are sampled by a fixed permutation of the
    # frozen field. Both scales are estimated without labels or examples.
    good=(idx>0).nonzero().ravel()
    perm=good[to(np.random.default_rng(6317).permutation(len(good)))]
    a0=(1-(F[good]*F[perm]).sum(-1)).clip(0,2)
    b0=(dc[good]-dc[perm]).square().sum(-1)
    scale_a=(da[valid].median()*a0.median()).sqrt().clamp_min(1.e-6)
    scale_b=(db[valid].median()*b0.median()).sqrt().clamp_min(1.e-6)
    w=valid*torch.exp(-dist/2)/(1+da/scale_a)/(1+db/scale_b)*z[j].sqrt()
    prefix=w.cumsum(1);cdf=(prefix/prefix[:,-1:].clamp_min(1.e-10)).contiguous()
    return j,cdf,idx
def estimate(meta,c,walkers=16,depth=4):
    adj,cdf,ix=mobility(meta,c)
    assert cdf.dtype==torch.float32 and ix.dtype==adj.dtype==torch.int32
    assert adj.is_contiguous() and ix.is_contiguous() and cdf.is_contiguous()
    out=torch.zeros((depth,K,K),device='cuda',dtype=torch.int32)
    status=fn(len(c),walkers,adj.data_ptr(),cdf.data_ptr(),ix.data_ptr(),out.data_ptr(),depth,torch.cuda.current_stream().cuda_stream)
    assert status==0
    n=to(np.bincount(c,minlength=K));n[0]=0
    assert (out.sum(2)==n[None,:]*walkers).all() and (out[:,:,0]==0).all()
    return out.float()/walkers
def scales(P):
    # Aggregate conductances from the last observed scale, extrapolating only
    # beyond the direct simulation. Leave all within-scale evidence unchanged.
    Q=(P+P.transpose(1,2))*.5
    v=Q.diagonal(dim1=1,dim2=2).clamp_min(.125).rsqrt()
    kernels=(Q*v[:,None,:]*v[:,:,None]).clip(0,1)
    last=Q[-1]
    d=last.sum(1).clamp_min(1.e-8).rsqrt()
    q=last*d[:,None]*d[None]
    result=list(kernels.unbind(0))
    for _ in range(4):
        q=q@q;q=q@q
        v=q.diagonal().clamp_min(1.e-8).rsqrt()
        result.append((q*v[:,None]*v[None]).clip(0,1))
    for h in result:h.fill_diagonal_(1.);h[0,0]=0
    return result

def save_kernel(sc,t):
    tic=time.time()
    meta,c,M=load(sc,t,('linked',))
    P=estimate(meta,c)
    K2=scales(P)
    path=cache/'surface'
    path.mkdir(exist_ok=True)
    # Integer tally in a single field. Cache only the compact graph kernels.
    packed=(torch.stack(K2)*255).round().byte().cpu().numpy()
    np.savez_compressed(path/f'{sc}_{t}.npz',heat=packed,identity=sh(c),input=sh(M['linked']))
    print(sc,t,round(time.time()-tic,3),torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(1)
    for t in os.environ.get('BF_TEACHERS',' '.join(teachers)).split():
        for sc in os.environ.get('BF_SCENES',' '.join(scenes)).split():save_kernel(sc,t)
