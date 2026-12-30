"""Independent arithmetic replay of B17. No dev files, target masks, or fitter imports."""
from pathlib import Path
import os,csv,json,numpy as np,torch
import contacts16 as c
HERE=Path(__file__).resolve().parent
c.LIVE=Path(os.environ['RAM17'])/'ply'
def logits(success,total):
    return torch.log(success+.5)-torch.log((total-success).clamp_min(0)+.5)
def verify(s,t):
    tag=c.job(s,t)
    src=HERE/'models'/tag
    meta=c.meta(src)
    source=c.meta(c.Z/'compact/spread'/tag)
    assert (source['scene'],source['teacher'])==(s,t)
    assert meta['target']=='adaptive' and meta['source']==source and meta['units']==32
    with np.load(src.with_suffix('.npz'))as u:
        y=u['bias17'];rec=u['statistics']
    assert c.sha(y)==meta['delta'] and c.sha(rec)==meta['statistics']
    assert c.sha(src.with_suffix('.npz').read_bytes())==meta['model']
    assert y.shape==(2048,2048) and y.dtype==np.int8
    z,m,X,Y=c.samples(s,t,*c.inputs(s,t))
    assert c.sha(z)==source['idx'] and c.sha(X.cpu().numpy())==source['contacts'] and c.sha(Y.cpu().numpy())==source['energy']
    a=X.mean(0);v=Y.mean(0)
    # Sum each directed experiment against other physical families only.
    N=m.sum()-m
    p=a@m;q=m@a
    removed=m*torch.diagonal(a)
    ls=logits(p-removed,N)
    lt=logits(q-removed,N)
    lstar=logits((q-removed)@m,N@m)
    uncertainty=(1-(v@m)/p.clamp_min(1e-8)).clamp(0,1)
    # Fresh feature centroids and a stable independent rank calculation.
    raw=c.ply(c.V14(s,t))[1][:,61:93]
    f=torch.nn.functional.normalize(c.tensor(raw.copy()),dim=1).cpu().numpy()
    ctr=c.tensor(c.incidence(z).T@f)/m[:,None].clamp_min(1)
    ctr[0]=0
    peer=(a*m)@ctr/p.clamp_min(1e-8)[:,None]
    delta=(1-(peer*ctr).sum(1)).cpu().numpy()
    w=m.cpu().numpy();order=np.argsort(delta,kind='stable')
    rank=np.empty_like(w)
    rank[order]=(np.cumsum(w[order])-.5*w[order])/w.sum()
    assert c.sha(rank)==source['het']
    d=c.tensor(rank)[:,None]
    B=uncertainty[:,None]*(d*(lstar-lt)+(1-d)*(ls[:,None]-lt))
    B.fill_diagonal_(0)
    B[(a<=0)|(m[None,:]==0)|(m[:,None]==0)]=0
    result=(B*32).round().clamp(-128,127).to(torch.int8).cpu().numpy()
    assert np.array_equal(result,y),tag
    assert np.isfinite(rec).all() and not y[0].any()and not y[:,0].any() and not y.diagonal().any()
    expected=(a>0)&(m[None,:]>0)&(m[:,None]>0);expected.fill_diagonal_(False)
    assert meta['entries']==int(expected.sum())
    assert meta['positive']==int((y>0).sum()) and meta['negative']==int((y<0).sum())
    return dict(scene=s,teacher=t,bias=c.sha(result),reproduced=y.size,different=int(np.count_nonzero(result!=y)),
        avg_uncertainty=float((uncertainty@m)/m.sum()),clipped=int((B.abs()>127/32).sum()))
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(1200*2**20/torch.cuda.get_device_properties(0).total_memory)
    with torch.inference_mode():
        checks=[]
        for s in c.SCENES:
            for t in c.FIELDS:
                checks.append(verify(s,t));print(s,t,checks[-1]['different'],flush=True)
    with (HERE/'replay.csv').open('w')as f:
        w=csv.DictWriter(f,list(checks[0]));w.writeheader();w.writerows(checks)
