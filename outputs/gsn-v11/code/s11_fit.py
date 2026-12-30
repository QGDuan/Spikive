"""Affine Gaussian-to-text-space readout learned only from matched feature pairs.

No class prototypes, click identities, camera masks or segmentation outputs are read.
One linearly compressed 33 x 1152 matrix for each frozen 32-D point field. Test-time
inputs are mean of nonempty normalized features of this model's active 3D IDs only.
"""
from s11_data import *
import time
import torch
D='cuda' if torch.cuda.is_available() else 'cpu'
if D=='cuda':
    torch.cuda.set_per_process_memory_fraction(.42)
    torch.backends.cuda.matmul.allow_tf32=False
def stats(X,I,V,subset):
    z=np.flatnonzero(subset)
    x=torch.as_tensor(X[z],device=D,dtype=torch.float64)
    x=torch.cat((torch.ones_like(x[:,:1]),x),1)
    i=torch.as_tensor(I[z].astype('i8'),device=D)
    # Accumulate per-centroid sums then undo target codebook quantization.
    table=torch.zeros(len(V),33,dtype=torch.float64,device=D)
    table.index_add_(0,i,x)
    gram=(x.T@x).cpu().numpy()/len(z)
    phi=table.cpu().numpy().T@V/len(z)
    assert np.allclose(gram[0,0],1)
    assert abs(gram.trace()-2)<1.e-5
    return gram,phi
def affine(xx,xy,reg=1/1536):
    # Intercept unpenalized, the same relative penalty in every scene/teacher.
    s=xx.copy()
    s[1:,1:]+=np.eye(len(s)-1)*((s.trace()-1)*reg)
    return np.linalg.solve(s,xy)
def lift(t,s):
    B=basis(s,t)
    return np.column_stack((np.eye(33)[:,0],B))
def cross_fit(s,t,cache,raw=False):
    charts={k:np.eye(33)if raw else lift(t,k) for k in SC}
    tr=train(s)
    assert s not in tr and all(group(k)!=group(s)for k in tr)
    xx=xy=0
    for k in tr:
        a,b=cache[k]
        F=charts[k]
        xx+=F.T@a@F/len(tr)
        xy+=F.T@b/len(tr)
    return charts[s]@affine(xx,xy)
def quality(xx,xy,w):
    # Absolute cosine of a *pooled* point cannot be recovered from moments.
    # Measure direction using the Frobenius correlation, plus centered explained variance.
    dot=np.sum(xy*w); norm=np.sum((xx@w)*w); err=1-2*dot+norm
    y=xy[0]
    m=xx[0]@w
    var=1-y@y; cv=dot-m@y;pred=norm-m@m
    return dict(mse=err,correlation=dot/max(norm,1.e-15)**.5,centered_corr=cv/max(var*pred,1.e-15)**.5,explained=1-err/max(var,1.e-15))
def run(t,rows,index):
    full={};val={};held={}
    for s in SC:
        start=time.monotonic()
        x=field(s,t);ids,bank=radio(s)
        ok=(ids>0)&np.any(x,1);chunk=split(s)
        n=ok.sum();nv=(ok&chunk).sum()
        full[s]=stats(x,ids,bank,ok)
        val[s]=stats(x,ids,bank,ok&chunk)
        held[s]=tuple((a*n-c*nv)/(n-nv)for a,c in zip(full[s],val[s]))
        print(t,s,'gaussians',n,'seconds',round(time.monotonic()-start,3),flush=True)
    for s in SC:
        for mode,w in [('local',affine(*full[s])),('spatial',affine(*held[s])),
                     ('transfer',cross_fit(s,t,full)),('naive',cross_fit(s,t,full,True))]:
            data=pack(w); k=s+'-'+t
            fit=train(s)if mode in ('transfer','naive')else [s]
            assert not set(fit).intersection({s})or mode in ('spatial','local')
            path=M if mode=='local'else M/mode
            path.mkdir(parents=True,exist_ok=True)
            (path/(k+'.bin')).write_bytes(data)
            config=source(s,t)
            if mode=='local':
                index[k]=dict(n=config['n'],plySha=config['ply_sha'],featureSha=config['feature_sha'],
                    sha=sha(data),bytes=len(data),fit=mode,align='radio3d_siglip2',projection='affine_i8_row32')
            split_name='holdout'if mode=='spatial'else 'all'
            xx,xy=val[s]if mode=='spatial'else full[s]
            for precision,w0 in [('float',w),('int8',unroll(data))]:
                rows.append(dict(scene=s,teacher=t,method=mode,fit=' '.join(fit),eval_set=split_name,quant=precision,
                    **quality(xx,xy,w0),sha=sha(data),plySha=config['ply_sha'],featureSha=config['feature_sha']))
            print(t,s,mode,round(rows[-1]['explained'],3),round(rows[-1]['centered_corr'],3),flush=True)
if __name__=='__main__':
    index={};rows=[]
    for t in TE:
        run(t,rows,index)
    csvout('fit',rows)
    assert len(index)==24 and len({i['sha']for i in index.values()})==24
    (M/'index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n')
    if D=='cuda':print('peak allocated bytes',torch.cuda.max_memory_allocated())
