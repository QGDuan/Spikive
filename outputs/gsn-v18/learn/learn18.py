"""V18: joint Hellinger/scale clustering and directed weight calibration.
Reads each frozen source's own four prior dry fits. No user clicks, labels,
text heads, predicted masks, nor other teachers enter the computation.
"""
import ctypes, time, os, json, argparse, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import contacts16 as c
c.LIVE = Path('/dev/shm/gsn18/ply')
HERE = Path(__file__).resolve().parent
RAM = Path(os.environ['LEARN18'])
K = c.K
sha = c.sha
tensor = c.tensor
def package(d, tag, arrays, rec):
    folder = HERE/d
    folder.mkdir(exist_ok=True,parents=True)
    p = folder/tag
    rec = dict(rec, arrays={k:sha(v)for k,v in arrays.items()})
    rec.update(W=rec['arrays']['gain'])
    with p.with_suffix('.part').open('wb') as fp:
        np.savez_compressed(fp,**arrays)
    rec['packed']=sha(p.with_suffix('.part').read_bytes())
    p.with_suffix('.part').replace(p.with_suffix('.npz'))
    p.with_suffix('.tmp').write_text(json.dumps(rec,indent=1))
    p.with_suffix('.tmp').replace(p.with_suffix('.json'))

def load(sc,t):
    tag=c.job(sc,t)
    cs,w,src=c.inputs(sc,t)
    fixed=c.Z/'compact/spread'/tag
    proof=c.meta(fixed)
    with np.load(fixed.with_suffix('.npz')) as pack:
        z=pack['codes']
        assert sha(pack['gain'])==proof['W'] and sha(z)==proof['idx']
    n=len(z)
    pth=c.LIVE/sc/(t+'.ply')
    parent=np.load(pth.with_suffix('.parent.npy'))
    assert sha(parent)==c.meta(pth)['parent_sha']
    _,xyz=c.ply(pth)
    frozen=xyz[:n,61:93].copy()
    assert sha(frozen)==proof['src'][0]['feature']
    assert np.array_equal(frozen[parent],xyz[:,61:93])
    f=F.normalize(tensor(frozen)).cpu().numpy()
    with np.load(c.Z/f'train/models/{tag}.npz') as data:raw=data['codes']
    b=raw[:n].copy();d=b.copy()
    d[parent[n:]]=raw[n:]
    obs=np.ascontiguousarray(np.stack([*cs,b,d],1),dtype=np.uint16)
    assert np.array_equal(obs>0,np.repeat((z>0)[:,None],6,axis=1))
    H=[c.incidence(cs[0]),c.incidence(cs[1]),(c.incidence(cs[2])+c.incidence(cs[3]))*.5]
    h,g=c.fourth(sc,t,src)
    H.append(h)
    assert ((h-(c.incidence(b)+c.incidence(d))*.5).nnz==0)
    assert proof['src']==src
    assert all(np.allclose(v.sum(axis=1),1)for v in H)
    assert np.array_equal((f*f).sum(1)>.5,z>0)
    return z,obs,f,H,[*w,g],proof

def masses(H):
    m=np.asarray(H.sum(0)).ravel().astype('f')
    m[0]=0
    return m

def address_kernel(w,m):
    # Sum of two positive-definite directional overlap kernels.
    def direction(a):
        x=(a*m[None,:]).clamp_min(0.).sqrt()
        gram=x@x.T
        d=gram.diagonal()
        return (2*gram)/(d[:,None]+d[None,:]).clamp_min(1.e-9)
    return .5*(direction(w)+direction(w.T))

def cluster(z,obs,f,H,W,passes=5):
    """Parent-measure kernel k-means; no N-by-N affinity matrix."""
    z=z.copy()
    valid=np.count_nonzero(z)
    mean=f.sum(0,dtype=np.float64)/valid
    sf=np.float32(max(1.e-6,1.-mean@mean))
    ks=[];scatters=[]
    for r,(h,w) in enumerate(zip(H,W)):
        mass=tensor(masses(h))
        gram=address_kernel(tensor(w)/255,mass)
        p=mass/valid
        mean_diag=gram.diagonal()@p
        if r>=2:
            a,b=obs[:,2*r-2:2*r].T
            ids=np.flatnonzero(a!=b)
            ix=torch.as_tensor(a[ids].astype('i8'),device='cuda')
            iy=torch.as_tensor(b[ids].astype('i8'),device='cuda')
            mean_diag-=.25*(gram[ix,ix]+gram[iy,iy]-2*gram[ix,iy]).sum()/valid
        scatter=(mean_diag-p@(gram@p)).clamp_min(1.e-6)
        ks.append(gram/(len(H)*scatter))
        scatters.append(float(scatter))
    dll=ctypes.CDLL(str(RAM/'assign.so'))
    dll.step18.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*11
    dll.step18.restype=None
    history=[]
    for j in range(passes+1):
        Z=c.incidence(z)
        m=masses(Z)
        center=(Z.T@f)/m[:,None].clip(1.)/sf
        center[0]=0.
        cost=tensor((center*center).sum(1)*sf)
        choices=[];tables=[]
        for h,k in zip(H,ks):
            overlap=tensor((Z.T@h).toarray())
            overlap[0]=0.; overlap[:,0]=0.
            if j<passes:
                # torch.max resolves equal overlaps using the first index.
                vals,ids=overlap.max(0)
                tmp=overlap.clone()
                tmp[ids,torch.arange(K,device='cuda')]=0.
                v2,i2=tmp.max(0)
                choices.append(torch.stack([ids*(vals>0),i2*(v2>0)],1).cpu().numpy())
            mix=overlap/tensor(m).clamp_min(1.)[:,None]
            row=mix@k
            cost+=(mix*row).sum(1)
            if j<passes:tables.append(row.cpu().numpy())
        cost=cost.cpu().numpy()
        explained=float((cost.astype('f8')@m)/valid)
        if history:assert explained+1.e-5>=history[-1]['explained']
        history.append(dict(pass_id=j,explained=explained,active=int((m>0).sum())))
        if j==passes:break
        out=np.empty_like(z)
        choice=np.ascontiguousarray(choices,dtype=np.uint16)
        args=[z,obs,choice,cost,*tables,f,center,out]
        assert all(x.flags.c_contiguous for x in args)
        assert all(x.dtype==np.float32 for x in args[3:-1])
        dll.step18(len(z),*[x.ctypes.data for x in args])
        moves=int((z!=out).sum())
        history[-1]['moves']=moves
        assert np.array_equal(z==0,out==0)
        z=out
        if moves==0:break
    return z,dict(history=history,scatters=[float(sf),*scatters])

def project(z,H,W):
    C=c.incidence(z)
    m=tensor(masses(C))
    O=[];T=[]
    for h,w in zip(H,W):
        mix=tensor((C.T@h).toarray());mix[0]=0.;mix[:,0]=0.
        mix/=mix.sum(1,keepdim=True).clamp_min(1.e-7)
        a=tensor(w)/255
        O.append(mix@a@mix.T)
        T.append(mix@a.square()@mix.T)
    return m,torch.stack(O),torch.stack(T)

def spread(a,v,m,centers):
    ex=(a@m).clamp_min(1.e-8)
    area=v@m
    rank=c.rank(area,m)[:,None]
    peer=((a*m)@centers)/ex[:,None]
    het=c.rank(1.-(peer*centers).sum(1),m)[:,None]
    amb=(1.-area/ex).clamp(0,1)[:,None]
    mutual=(c.align(a,m)*c.align(a.T,m)).sqrt()
    g=(a*(1.-a)).clamp_min(0)
    base=a+g*(mutual-rank)*het
    # A high-similarity, heterogeneous contact is eligible for a learned
    # incremental boost. Additional activation is constrained by the headroom.
    step=g*mutual*het
    step.fill_diagonal_(0)
    return base,torch.minimum(step,(1.-base).clamp_min(0)),rank,het,amb

def bias(a,m,het,amb):
    # Kept identical to V17 adaptive homeostasis on the same raw moments.
    def odds(pos,n):
        return (.5+pos).log()-(.5+(n-pos).clamp_min(0.)).log()
    seen=(a>0)&(m[:,None]*m>0)
    seen.fill_diagonal_(False)
    N=m.sum()-m
    pos=m@a-a.diagonal()*m
    y=a@m-a.diagonal()*m
    center=odds(pos@m,N@m).expand_as(pos)
    sender=odds(y,N)
    receiver=odds(pos,N)
    home=(center-receiver)[None,:]
    relative=sender[:,None]-receiver[None,:]
    change=amb*(het*home+(1.-het)*relative)
    return torch.where(seen,change*32,0.).round().clamp(-128,127).to(torch.int8)

def calibrate(U,V,m,centers):
    # Predict persistence for an arriving event. Contact-conditioned risk
    # E[w*(w-p)^2] in each omitted density perturbation needs E[w^2].
    fold=[]
    for i in range(4):
        a=(U.sum(0)-U[i])/3
        v=(V.sum(0)-V[i])/3
        p,delta,_,_,_=spread(a,v,m,centers)
        numer=((V[i]-U[i]*p)*delta)@m
        denom=(U[i]*delta.square())@m
        fold.append(torch.stack([numer,denom]))
    obs=torch.stack(fold).sum(0)
    # Pool a single mean row as a low-data stabiliser.
    eff=obs[:,m>0].mean(1,keepdim=True)
    num,den=obs+eff
    beta=(num/den.clamp_min(1.e-9)).clamp(0,1)*(m>0)
    reduction=(m*(2*beta*obs[0]-beta.square()*obs[1])).sum()
    return beta[:,None],float(reduction/m.sum().square())

def solve(z,f,H,W,old):
    m,U,V=project(z,H,W)
    a=U.mean(0);v=V.mean(0)
    centers=tensor(c.incidence(z).T@f)/m[:,None].clamp_min(1);centers[0]=0.
    p,delta,rank,het,amb=spread(a,v,m,centers)
    B=bias(a,m,het,amb).cpu().numpy()
    beta,gain=calibrate(U,V,m,centers)
    def encode(y):
        q=(y.clamp(0,1)*255).round().byte().cpu().numpy()
        np.fill_diagonal(q,(m.cpu().numpy()>0).astype('u1')*255)
        q[:,0]=q[0,:]=0
        return q
    ref=encode(p);new=encode(p+beta*delta)
    if old is not None:
        assert sha(U.cpu().numpy())==old['contacts'] and sha(V.cpu().numpy())==old['energy']
        assert sha(het.cpu().numpy())==old['het']
        assert sha(ref)==old['W']
        q=HERE.parents[1]/'gsn-v17/bias/models'/c.job(old['scene'],old['teacher'])
        assert sha(B)==c.meta(q)['delta']
    stats=torch.cat([rank,het,amb,beta],dim=1)
    stats[m==0]=0.
    assert np.all(new>=ref)
    payload=dict(codes=z,spread=ref,gain=new,bias17=B,scale=stats.cpu().numpy())
    rec=dict(idx=sha(z),spread=sha(ref),delta=sha(B),valid=int((z>0).sum()),
             contacts=sha(U.cpu().numpy()),energy=sha(V.cpu().numpy()),
             active=int((m>0).sum()),changes=int((ref!=new).sum()),
             correction=float((m@beta).item()/m.sum()),lift_risk_reduction=gain)
    return payload,rec

def run(sc,t,dest):
    tic=time.monotonic()
    tag=c.job(sc,t)
    z,obs,f,H,W,old=load(sc,t)
    files={s:sha((HERE/s).read_bytes())for s in ('learn18.py','assign18.cc','train18.sh','env18.sh')}
    base=dict(scene=sc,teacher=t,n=len(z),source=old['src'],old_idx=sha(z),old_W=old['W'],files=files)
    payload,trace=solve(z,f,H,W,old)
    package(dest+'fixed',tag,{k:payload[k] for k in ('gain','scale')},base|trace)
    del payload
    z2,cluster_log=cluster(z,obs,f,H,W)
    payload,trace=solve(z2,f,H,W,None)
    trace.update(cluster_log)
    trace.update(moved=int((z!=z2).sum()),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    package(dest+'models',tag,payload,base|trace)
    print(tag,'moved',trace['moved'],'gain',trace['changes'],'beta',round(trace['correction'],5),
          'risk',round(trace['lift_risk_reduction'],7),'MiB',round(trace['peak_mib']),'s',round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenes',nargs='+',choices=c.SCENES,default=c.SCENES)
    parser.add_argument('--fields',nargs='+',choices=c.FIELDS,default=c.FIELDS)
    parser.add_argument('--scratch',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(3700*2**20/torch.cuda.get_device_properties(0).total_memory)
    with torch.inference_mode():
        for sc in args.scenes:
            for t in args.fields:
                run(sc,t,str(RAM/'trial')+'/' if args.scratch else '')
