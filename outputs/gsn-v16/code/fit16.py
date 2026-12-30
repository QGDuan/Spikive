"""Learn a density-stable, factorised directed synapse. No clicks, masks or labels as input."""
from data16 import *
import torch, time, argparse
from scipy import sparse
K=2048
def tensor(y):
    return torch.as_tensor(y,device='cuda',dtype=torch.float32)
def inputs(s,t):
    tag=job(s,t);d=R/'stage'/tag
    c=np.fromfile(d.with_suffix('.c'),'<u2');W=np.fromfile(d.with_suffix('.w'),'u1').reshape(K,K)
    rec=meta(d); n=len(c)
    h,x=ply(V/f'ply/{s}/{t}.ply')
    assert sha(c)==rec['idx'] and sha(W)==rec['W'] and sha(x[:,61:93])==rec['feature']
    cs=[c];ws=[W];src=[rec]
    for mode in ('X','I'):
        a=U/'refit'/mode/'models'/tag
        r=meta(a)
        with np.load(a.with_suffix('.npz')) as f:
            b=f['codes'];w=f['gain'].reshape(K,K);link=json.loads(str(f['link']))
        assert (r['weights']['scene'],r['weights']['teacher'])==(s,t)
        assert sha(b)==r['weights']['idx'] and sha(w)==r['weights']['W']
        if mode=='X':
            assert len(b)==n and r['feature']==rec['feature'];cs.append(b)
        else:
            p=np.load(U/f'ply/{s}/{t}.parent.npy')
            assert sha(x[:,61:93][p])==r['feature']==link['feature_sha'] and len(b)==len(p)
            assert np.array_equal(p[:n],np.arange(n)) and np.bincount(p).max()==2
            # A split contributes two half-addresses, unobserved aliases have no weight.
            u=b[:n].copy();v=u.copy();v[p[n:]]=b[n:]
            v[v==0]=u[v==0];u[u==0]=v[u==0]
            cs.extend([u,v])
        ws.append(w)
        src.append(dict(idx=r['weights']['idx'],W=r['weights']['W'],feature=r['feature']))
    return np.stack(cs),np.stack(ws),src

def incidence(c):
    n=len(c);m=sparse.csr_matrix((np.ones(n,dtype='f'),(np.arange(n),c)),shape=(n,K))
    return m
def learn(s,t):
    tic=time.monotonic()
    cs,w,src=inputs(s,t);n=cs.shape[1]
    B=[incidence(cs[0]),incidence(cs[1]),(incidence(cs[2])+incidence(cs[3]))*.5]
    A=[tensor(u)/255 for u in w]
    indices=[[torch.as_tensor(cs[k].astype('i8'),device='cuda') for k in ids]for ids in [[0],[1],[2,3]]]
    # E[i,r,s] = <P_r(i,:),P_s(i,:)> without constructing any N by N matrix.
    # P_r = B_r A_r B_r^T. Every physical family has unit mass.
    moments={}
    for i in range(3):
        for j in range(i,3):
            mat=A[i] @ tensor((B[i].T@B[j]).toarray()) @ A[j].T
            a=indices[i];b=indices[j]
            moments[i,j]=moments[j,i]=sum(mat[u,v]for u in a for v in b)/(len(a)*len(b))
    valid=tensor(cs[:3]>0)
    def disagreement(i,j):
        x=moments[i,i]+moments[j,j]
        # Bounded relative squared disagreement, one effective observation of uncertainty.
        return ((x-2*moments[i,j]).clamp_min(0)+1)/(x+1)
    risk=torch.stack([sum(disagreement(i,j)*valid[j] for j in range(3)if i!=j)/(valid.sum(0)-valid[i]).clamp_min(1) for i in range(3)])
    precision=valid/risk.clamp_min(torch.finfo(torch.float32).eps)
    weights=precision/precision.sum(0).clamp_min(1e-12)
    assert torch.isfinite(weights).all()
    # Cold start one-view solution. Non-observed families have no synaptic mass.
    assert torch.allclose(weights.sum(0),valid.any(0).float(),atol=1e-5)
    # Nuisance study. Project each other density onto each address set. A ridge
    # term penalizes drifting from the direct observation in unrepeatable cells.
    calibrated=[]
    for i in range(3):
        g=tensor(np.asarray(B[i].sum(axis=0)).reshape(-1))
        peer=torch.zeros_like(A[i])
        for j in range(3):
            if j==i:continue
            m=tensor((B[i].T@B[j]).toarray());m[:,0]=0;m[0]=0
            m=m/m.sum(1,keepdim=True).clamp_min(1e-9)
            peer+=.5*(m@A[j]@m.T)
        # Difference between conditional means estimates how much mass is
        # lost by the quantizer. Preserve row energy only inside direct support.
        norm=lambda x:torch.sqrt(x.square()@g)
        ratio=norm(A[i])/norm(peer).clamp_min(1e-9)
        estimate=(peer*ratio[:,None]).clamp(0,1)
        e=tensor(B[i].T@risk[i].cpu().numpy())/g.clamp_min(1.)
        value=A[i]+e[:,None]*(estimate-A[i])
        value[0]=0;value[:,0]=0;value.diagonal().copy_(A[i].diagonal())
        calibrated.append((value*255).round().byte().cpu().numpy())
    coeff=weights.cpu().numpy().astype('<f4');cal=np.stack(calibrated)
    tag=job(s,t)
    dst=Z/'models'/tag
    evidence=dict(scene=s,teacher=t,sources=src,n=n,codes=sha(cs),raw=sha(w),cal=sha(cal),alpha=sha(coeff),
        mean_alpha=coeff.mean(1).tolist(),errors=risk.mean(1).cpu().tolist(),energy_change=int((cal!=w).sum()),
        elapsed=time.monotonic()-tic,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    for k,v in dict(alpha=coeff,cal=cal,codes=cs,raw=w).items():
        v.tofile((R/'mix'/tag).with_suffix('.'+k))
    with dst.with_suffix('.part').open('wb')as f:np.savez_compressed(f,alpha=coeff,codes=cs,cal=cal)
    dst.with_suffix('.part').replace(dst.with_suffix('.npz'))
    dst.with_suffix('.json').write_text(json.dumps(evidence,indent=1))
    print(s,t,evidence['elapsed'],evidence['mean_alpha'],evidence['peak_mib'])
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(1700*2**20/torch.cuda.get_device_properties(0).total_memory)
    for sc in sys.argv[1:] or SCENES:
        for t in FIELDS:learn(sc,t)
