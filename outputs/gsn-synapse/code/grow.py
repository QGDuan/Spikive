"""Freeze geometry. Accumulate positive/negative evidence over training views.
No evaluation camera, seed list, selected object, semantic update or labels.
The 4096 uniformly sampled receiver IDs are a compute budget, not train labels.
"""
from context import Context, DATA
from pathlib import Path
import time, numpy as np, torch, json,sys
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'gsn-interactive'
K=6; CAP=4096
def anchors(n):
    return np.sort(np.random.default_rng(2026).choice(n,min(n,CAP),replace=False)).astype('i4')
def index(C,J):
    for q,code,bits,loc,cf in C.tables:
        # A source's masked proposal may include another GS whose own proposal differs.
        chosen=code[loc].astype('i4')
        hit=np.zeros((len(q),len(J)),dtype='u1')
        hit[1:,:]=np.unpackbits(bits[loc[J]],axis=1,count=len(q)-1).T
        yield tuple(torch.as_tensor(a.copy(),device='cuda') for a in (chosen,q[chosen].astype('i4'),cf,cf[J],hit))
def synapses(xyz,source,J,tables):
    num=len(source);shape=(num,len(J))
    pos=torch.zeros(shape,dtype=torch.int32,device='cuda')
    tot=torch.zeros_like(pos);support=torch.zeros_like(pos)
    for row,quality,c,cJ,answers in tables:
        w=torch.minimum(c[source,None],cJ[None,:])*quality[source,None]
        plus=w*torch.index_select(answers,0,row[source])
        pos.add_(plus);tot.add_(w);support.add_(plus>=13770)
    post=(pos.float()+12750.)/(tot.float()+51000.)
    d=xyz[J][None,:,:]-xyz[source][:,None,:]
    length=d.norm(dim=2)
    ok=(support>=3)&(pos>=102000)&(10*pos>=9*tot)&(length>1e-8)
    # Range saturates at a scale determined by the supported targets of this GS.
    scale=((length.square()*ok).sum(1,keepdim=True)/ok.sum(1,keepdim=True).clamp_min(1)).sqrt()
    score=torch.where(ok,post*length/(length+scale).clamp_min(1e-8),0.)
    # Matched top-k control uses the exact same admissible targets and scores.
    plain=torch.topk(score,K,dim=1).indices
    plainval=torch.gather(score,1,plain)
    unit=d/length[:,:,None].clamp_min(1e-8)
    R=torch.arange(num,device='cuda')
    def pack(j,p):
        return torch.where(p>0,((J[j].int()+1)<<8)|torch.round(torch.gather(post,1,j)*255).int(),0)
    out=[]
    for _ in range(K):
        m,at=score.max(1)
        out.append(pack(at[:,None],m[:,None]))
        axis=unit[R,at]
        cos=(unit*axis[:,None,:]).sum(2)
        score.masked_fill_(cos>.7071067811865476,0.)
    fan=torch.cat(out,1)
    blind=pack(plain,plainval)
    blind.masked_fill_(fan==0,0)
    return torch.stack((fan,blind),0).cpu().numpy().astype('<u4')
@torch.no_grad()
def fit(name,block=2048):
    C=Context(name)
    xyz=np.load(OLD/'models'/f'{name}.npz')['xyz']
    assert len(xyz)==C.n and C.n<2**24-1
    J=anchors(C.n);tables=list(index(C,J))
    x=torch.as_tensor(xyz,device='cuda');a=torch.as_tensor(J,device='cuda')
    out=np.empty((2,C.n,K),'<u4')
    for start in range(0,C.n,block):
        src=torch.arange(start,min(start+block,C.n),device='cuda')
        out[:,start:start+len(src)]=synapses(x,src,a,tables)
    assert np.array_equal(out[0]!=0,out[1]!=0)
    for i,kind in enumerate(('fan','top')):
        f=ROOT/'models'/f'{name}_{kind}.npy'
        np.save(f,out[i],allow_pickle=False)
    n=int((out[0]!=0).sum())
    print(name,C.n,n,round(n/C.n,3),'no edges',int((out[0,:,0]==0).sum()),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        start=time.time();fit(name);print('seconds',round(time.time()-start,2),flush=True)
