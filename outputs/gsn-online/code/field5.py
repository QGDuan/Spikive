"""Recompute individual RBF-SH fits for explanation, using only archived training tokens."""
from audit5 import *
from batch5_source import graph_files
from click5 import vertices
import context,torch,joint_rbf as j
@torch.no_grad()
def observe(sc):
    with graph_files('v5',sc,archive=True)as path:
        context.DATA=path/'net/tokens'
        c=context.Context(sc)
        trust=np.fromfile(path/f'net/models/{sc}_trust.bin','u1')
    n=c.n
    X=torch.as_tensor(vertices(sc,'joint')[0][:,:3].copy(),device='cuda')
    centers=[z for z in read(M/f'aligned_{sc}.csv')if z['direction']=='A' and z['source']=='True' and z['click']=='0' and z['method']=='aligned_scale' and int(z['seed'])>=0]
    S=torch.as_tensor([int(z['seed'])for z in centers],device='cuda')
    anchors=np.sort(np.random.default_rng(97).choice(n,8192,replace=False))
    J=torch.as_tensor(anchors,device='cuda');v=X[J][None]-X[S,None]
    truth=j.teacher(list(j.index(c,anchors)),S,J)
    d=v.norm(dim=-1);r=j.radius(d,truth);pos=truth.sum(1).tolist()
    u=d/r;g=j.kernel(u)*(j.envelope(u)*(d>1.e-8))[:,:,None]
    D=g[:,:,:,None]*j.sh(j.unit(v),2)[:,:,None,:]
    coef=j.ridge(D,truth,2).half().float();assert torch.isfinite(coef).all()
    rad=j.ridge(g[:,:,:,None],truth,0).half().float()
    held=np.sort(np.random.default_rng(79).choice(np.setdiff1d(np.arange(n),anchors),8192,replace=False))
    J=torch.as_tensor(held,device='cuda');v=X[J][None]-X[S,None]
    truth=j.teacher(list(j.index(c,held)),S,J)
    d=v.norm(dim=-1);u=d/r;e=j.envelope(u)*(d>1.e-8)
    pair=j.predict(coef,j.sh(j.unit(v),2),j.kernel(u),e)>=.5
    simple=(j.kernel(u)*rad.squeeze(-1)[:,None,:]).sum(2)*e>=.5
    tp=(truth&pair).sum(1).tolist();un=(truth|pair).sum(1).tolist()
    conf=np.rint(255*np.array(tp)/(np.array(un)+2)).astype('u1')
    ids=S.cpu().numpy()
    # Check near equality against the trust byte compiled at the end of training.
    print(sc,len(S),'max trust error',np.max(np.abs(conf.astype(int)-trust[ids])),flush=True)
    rows=[]
    for i,z in enumerate(centers):
        rows.append(dict(scene=sc,idx=int(z['idx']),name=z['name'],view=int(z['src']),x=int(z['x']),y=int(z['y']),
          seed=int(S[i]),radius=float(r[i]),train_positive=pos[i],trust=int(trust[ids[i]]),
          refit_trust=int(conf[i]),hold_tp=tp[i],hold_union=un[i],radial_tp=int((truth[i]&simple[i]).sum()),
          radial_union=int((truth[i]|simple[i]).sum()),c=coef[i].tolist()))
    return rows
if __name__=='__main__':
    vals=[]
    for s in SCENES:vals+=observe(s)
    output('field5',[{k:v for k,v in z.items() if k!='c'}for z in vals])
    (OUT/'field5.js').write_text('window.FIELDS='+json.dumps(vals,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';')
