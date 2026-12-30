"""Class-free 3D feature distillation with one ReLU layer and a linear skip.

Only trained fields and matched 3D descriptors are read. No images, labels, or
vocabulary. A shared compute graph is used for all source checkpoints and scenes.
"""
from s11_data import *
import torch
import torch.nn.functional as F
import time
from torch import nn
D='cuda' if torch.cuda.is_available() else 'cpu'
if D=='cuda':
    torch.cuda.set_per_process_memory_fraction(.42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
H=160
rank=128
STEPS=640
BATCH=3072
target=R/'models/semmlp'
target.mkdir(exist_ok=True,parents=True)
def fit(X,I,V,train_subset):
    # Covariance targets via a 128-d orthogonal projection; optimize nonlinear
    # features there, restore all 1152 dimensions in the final exact fit.
    torch.manual_seed(307)
    ix=torch.nonzero(train_subset,as_tuple=True)[0]
    hist=torch.bincount(I[ix],minlength=len(V)).to(torch.float32)
    hist/=hist.sum()
    center=hist@V
    Y=V-center
    cov=Y.T@(Y*hist[:,None])
    eig,basis=torch.linalg.eigh(cov)
    proj=basis[:,-rank:]
    kept=float(eig[-rank:].sum()/eig.sum())
    target=Y@proj*(rank/eig.sum()).sqrt()
    module=nn.Sequential(nn.Linear(32,H),nn.ReLU(),nn.Linear(H,rank))
    module.to(D)
    # A data-independent rescaling gives unit RMS to individual input channels.
    model_x=X*32**.5
    opt=torch.optim.AdamW(module.parameters(),lr=.005,weight_decay=.01)
    for step in range(STEPS):
        if step==int(.75*STEPS):
            for group in opt.param_groups:group['lr']=.0015
        pick=ix[torch.randint(len(ix),(BATCH,),device=D)]
        loss=F.mse_loss(module(model_x[pick]),target[I[pick]])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        U=torch.cat((module[0].bias[None,:],module[0].weight.T*32**.5),dim=0)
        # Solve for the output in double precision. Add an unpenalized intercept
        # and a direct linear skip, and regularize feature scales by their moments.
        count=33+H
        A=torch.zeros((count,count),device=D,dtype=torch.float64)
        bins=torch.zeros((len(V),count),device=D,dtype=torch.float64)
        for k in ix.split(32768):
            x=X[k]
            aug=torch.cat((torch.ones_like(x[:,:1]),x,F.relu(x@U[1:]+U[0])),dim=1).double()
            A+=aug.T@aug
            bins.index_add_(0,I[k],aug)
        Q=bins.T@V.double()
        S=A.diagonal()[1:].clone()
        A.diagonal()[1:]+=S.clamp_min(1.e-12)*(count-1)/1536.
        W=torch.linalg.solve(A,Q)
        return U.cpu().numpy(),W.cpu().numpy(),unit(center.cpu().numpy()),kept
def mpack(U,W):
    assert U.shape==(33,H) and W.shape==(33+H,1152) and np.isfinite(W).all() and np.isfinite(U).all()
    scale=np.maximum(np.max(np.abs(W),1)/127,1e-18).astype('<f4')
    q=np.rint(W/scale[:,None]).clip(-127,127).astype('i1')
    return U.astype('<f4').tobytes()+scale.tobytes()+q.tobytes()
def munpack(b):
    assert len(b)==244228
    W=np.frombuffer(b,'i1',(33+H)*1152,4*(33*H+33+H)).reshape(33+H,1152)*np.frombuffer(b,'<f4',33+H,4*33*H)[:,None]
    U=np.frombuffer(b,'<f4',33*H).reshape(33,H)
    return U,W
def val(X,I,V,subset,U,W,c,kind):
    ix=torch.nonzero(subset,as_tuple=True)[0]
    M=torch.tensor(c,dtype=torch.float32,device=D)
    U=torch.tensor(U.copy(),device=D);W=torch.tensor(W.copy(),device=D)
    count=0;dot=0.;dot0=0.;loss=0.;energy=0.
    for k in ix.split(8192):
        x=X[k]
        if kind=='linear':out=W[0]+x@W[1:]
        else:out=W[0]+x@W[1:33]+F.relu(x@U[1:]+U[0])@W[33:]
        y=V[I[k]]
        obs=out-(out@M)[:,None]*M
        tgt=y-(y@M)[:,None]*M
        count+=len(k)
        dot+=torch.sum(F.cosine_similarity(obs,tgt))
        dot0+=torch.sum(F.cosine_similarity(out,y))
        loss+=((obs-tgt)**2).sum()
        energy+=(tgt**2).sum()
    return dict(n=count,mean_cos=float(dot0/count),tangent_cos=float(dot/count),explained=float(1-loss/energy))
def run(s,t,index,rows,output=target,source_field=None,metadata=None):
    start=time.monotonic()
    raw=field(s,t) if source_field is None else source_field;codes,bank=radio(s)
    ok=np.any(raw,1)&(codes>0)
    hold=ok&split(s)
    X=torch.tensor(raw,device=D)
    I=torch.tensor(codes.astype('i8'),device=D)
    V=torch.tensor(bank,device=D)
    ix=torch.tensor(hold,device=D)
    for mode,mask in [('spatial',ok&~hold),('local',ok)]:
        U,W,c,kept=fit(X,I,V,torch.tensor(mask,device=D))
        b=mpack(U,W)
        key=s+'-'+t
        path=output if mode=='local' else output/'spatial'
        (path/'raw').mkdir(parents=True,exist_ok=True)
        (path/'raw'/(key+'.bin')).write_bytes(b)
        Q=W-np.outer(W@c,c)
        tangent=mpack(U,Q)
        (path/(key+'.bin')).write_bytes(tangent)
        if source_field is None and t in TE:
            linear=unroll(((M if mode=='local'else M/'spatial')/(key+'.bin')).read_bytes())
        else:
            from s11_fit import affine,stats
            buf=pack(affine(*stats(raw,codes,bank,mask)))
            linear=unroll(buf)
            (path/'affine').mkdir(exist_ok=True)
            (path/'affine'/(key+'.bin')).write_bytes(buf)
        linear_t=pack(linear-np.outer(linear@c,c))
        (path/'linear').mkdir(exist_ok=True)
        (path/'linear'/(key+'.bin')).write_bytes(linear_t)
        if mode=='local':
            cfg=source(s,t) if metadata is None else metadata
            index[key]=dict(n=cfg['n'],plySha=cfg['ply_sha'],featureSha=cfg['feature_sha'],sha=sha(tangent),bytes=len(tangent),fit='local',align='radio3d_siglip2',projection='mlp_160_skip_tangent')
        else:
            for variant,p,q in [('linear',U,linear),('raw',*munpack(b)),('tangent',*munpack(tangent))]:
                score=val(X,I,V,ix,p,q,c,variant)
                rows.append(dict(teacher=t,scene=s,kind=variant,variance_kept=kept,**score))
                print(s,t,mode,variant,round(score['mean_cos'],4),round(score['tangent_cos'],4),round(score['explained'],4),flush=True)
    print('time',s,t,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    index={};rows=[]
    for s in SC:
        for t in TE:
            run(s,t,index,rows)
            csvout('mlp_spatial',rows)
            (target/'index.json').write_text(json.dumps(index,indent=2)+'\n')
    if D=='cuda':print('peak allocated bytes',torch.cuda.max_memory_allocated())
