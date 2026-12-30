"""One exploratory address update across all eight scenes, separate from the blind benchmark."""
from infer import *
from seal import check
from edge import route
from learn import fit_evidence,cuda,torch
import datetime
J=HERE/'reach'
def balance(r,m,n,s):
    # Maintain the original field's expected number of emitter contacts
    # including the supported W=0/1 entries. Fit a shift for each source row.
    v=n>0
    q=(s+r)/(1+n)
    wt=v*m[None,:]
    goal=(r*wt).sum(1)
    lo,hi=torch.full_like(m,-30.),torch.full_like(m,30.)
    a=torch.logit(q.clamp(1.e-6,1-1.e-6))
    for _ in range(26):
        b=(hi+lo)*.5
        over=(torch.sigmoid(a-b[:,None])*wt).sum(1)>goal
        hi=torch.where(over,hi,b);lo=torch.where(over,b,lo)
    return torch.where(v,torch.sigmoid(a-(.5*(hi+lo))[:,None]),r)
def prepare(s,t):
    tag=job(s,t)
    with np.load(X/f'compact/spread/{tag}.npz')as src:
        codes=src['codes'];raw=src['gain'].reshape(K,K)
    C=meta(HERE/f'models/{tag}')
    w=route(raw,codes,C['params']['wbCentered'])
    proof=meta(HERE/f'metrics/proof/{tag}_U20')
    assert sha(w)==proof['model']['extra']['axWCentered']
    m=cuda(np.bincount(codes,minlength=K));m[0]=0
    packets,info=fit_evidence(tag,cuda(raw)/255,m)
    assert info==meta(HERE/f'train/checks/{tag}')
    n,y=packets.sum(0);r=cuda(w)/255.
    tot=sum1=sum2=0.
    for k in range(3):
        h,g=packets[k]
        a=balance(r,m,n-h,y-g)-r
        # Squared prediction loss on three rotating blocks of training views.
        sum1+=float((a*(g-h*r)).double().sum())
        sum2+=float((h*a*a).double().sum())
        tot+=float(h.double().sum())
    q=balance(r,m,n,y)
    p=F/f'tmp/reach_{tag}.npy'
    np.save(p,q.cpu().numpy())
    return dict(tag=tag,train_field=sha(raw),start=sha(w),teacher=t,scene=s,
                raw_projection=sha(q.cpu().numpy()),linear=sum1/tot,quadratic=sum2/tot)
def train():
    record=check()
    out=[]
    for t in FIELDS:
        per=[prepare(s,t)for s in SCENES]
        a=sum(r['linear']for r in per);b=sum(r['quadratic']for r in per)
        scale=float(np.clip(a/b,0,1))
        for r in per:
            tag=r['tag'];r['weight']=scale
            with np.load(X/f'compact/spread/{tag}.npz')as src:
                codes=src['codes'];raw=src['gain'].reshape(K,K)
            w=route(raw,codes,meta(HERE/f'models/{tag}')['params']['wbCentered'])
            blended=np.rint((1-scale)*w+255.*scale*np.load(F/f'tmp/reach_{tag}.npy')).astype('u1')
            assert not blended[:,0].any() and not blended[0].any()
            r.update(digest=sha(blended),added=int(((blended>127)&(w<128)).sum()),lost=int(((blended<128)&(w>127)).sum()),
                     from_zero=int(((blended>127)&(w==0)).sum()))
            # Only changed entries are needed at replay.
            changed=np.flatnonzero(blended!=w).astype('i4')
            np.savez_compressed(J/f'weights/{tag}.npz',idx=changed,val=blended.flat[changed])
            out.append(r)
        print(t,scale,sum(r['added']for r in per),sum(r['lost']for r in per),flush=True)
    claim=dict(when=datetime.datetime.now().astimezone().isoformat(),config=record['methods']['U20'],fields=out,
               code_sha=sha((J/'addresses.py').read_bytes()),status='Exploratory after scoring. Update only emitter contacts from frozen teacher camera moments. No selection or refit of B. One optimum per teacher, no evaluation labels.')
    with (J/'lock.json').open('x')as f:json.dump(claim,f,indent=1)
if __name__=='__main__':
    (J/'weights').mkdir(exist_ok=True)
    assert not (J/'lock.json').exists()
    train()

