"""Observe the entire population, including the part censored by the old event graph.
All inputs are from a single field and its original training cameras."""
from state22 import *
import torch
from scipy.sparse import csr_matrix
from learn import fit_evidence,cuda
from pathlib import Path
def readfield(tag):
    sc,t=tag.split('_')
    p=LIVE/sc/f'{t}.ply'
    h=meta(p)
    with np.load(X/f'compact/spread/{tag}.npz')as a:
        code=a['codes'].copy();W=a['gain'].reshape(K,K)
    n=len(code)
    raw=np.memmap(p,'<f4',mode='r',offset=h['header'],shape=(h['n'],110))
    f=raw[:n,61:93].copy()
    a=meta(J/f'metrics/fits/{tag}.state.json')
    assert a['scene']==sc and a['teacher']==t and sha(f)==a['feature']
    f/=np.linalg.norm(f,axis=1,keepdims=True).clip(1e-12)
    assert np.array_equal((f!=0).any(1),code!=0)
    return code.astype('i4'),W,f

def select(code,tag):
    a=meta(J/f'metrics/fits/{tag}.state.json')
    with np.load(L/f'record/{tag}.npz')as pack:
        assert all(sha(pack[k])==v for k,v in a['digest'].items())
        seeds=pack['seed']
        assert np.array_equal(seeds,a['stimulus'])
        n=len(code);m=len(seeds)
        tm=np.zeros((m,n),'<u2')
        tm.flat[pack['idx']]=pack['age']
        touch=np.unpackbits(pack['contact'],axis=1,count=n)
    mass=np.bincount(code,minlength=K)
    # Systematic sampling over every occupied nonzero address, correct for inclusion.
    idx=np.argsort(code,kind='stable')
    starts=mass.cumsum()-mass
    groups=np.flatnonzero(mass[1:])+1
    rng=np.random.default_rng(210019)
    count=np.minimum(4,mass[groups])
    group=np.repeat(groups,count).astype('i4')
    part=np.arange(len(group))-np.repeat(count.cumsum()-count,count)
    jitter=np.repeat(rng.uniform(size=(m,len(groups))),count,axis=1)
    offset=(part+jitter)*mass[group]/np.repeat(count,count)
    rows=idx[starts[group]+np.floor(offset).astype('i4')].astype('i4')
    assert np.all(code[rows]==group)
    weight=mass[group]/np.repeat(count,count)
    return seeds,tm,touch,rows,weight

def support(tag,code,W,mass):
    src=trdir(tag)
    check=meta(J/f'train/checks/{tag}')
    assert check==meta(HERE/f'train/checks/{tag}')
    ev,info=fit_evidence(tag,cuda(W)/255,cuda(mass))
    n,y=ev.sum(0)
    # Moment is a contextual measurement, not the event decision.
    u=(y/n.clamp_min(1e-10)).clamp(0,1)
    raw=torch.round(255*u*(n/(1+n))).byte().cpu().numpy()
    # Retain the quantized same-field moment for live inference, without a camera table.
    np.savez_compressed(J/f'models/{tag}.responses.npz',support=raw)
    return raw

def vote(tag,seeds,receivers,code,W):
    """Receiver and seed must both be visible. Mix queries by their own profile."""
    m,k=receivers.shape
    yes,count,square=np.zeros((3,m,k),'d')
    seed_matrix=W[code[seeds]].astype('f')/255
    check=meta(J/f'train/checks/{tag}')
    with np.load(trdir(tag))as h:
        for v in range(15):
            a=h[f'a{v}'];mass=h[f'm{v}'];score=h[f's{v}']
            assert sha(a)==check['train'][v]['response'] and sha(mass)==check['train'][v]['mass']
            addr=a.astype('f')/255
            vis=h[f'vis{v}'].astype('f')/255;pos=h[f'pos{v}']
            masks=np.unpackbits(h[f'bits{v}'],axis=1,count=len(score))
            qa=masks[pos[seeds]]*score
            sim=((seed_matrix*mass)@addr)**2/np.maximum(((seed_matrix**2)@mass)[:,None]*((addr*addr).T@mass)[None,:],1e-9)
            q=qa*sim
            p=q/np.maximum(q.sum(1,keepdims=True),1e-12)
            confidence=np.sqrt(np.minimum(1,q.sum(1)/np.maximum(qa.sum(1),1e-12)))
            packed=csr_matrix(p)@np.ascontiguousarray(masks.T,dtype='f')
            hit=np.clip(packed[np.arange(m)[:,None],pos[receivers]],0,1)
            w=(confidence*vis[seeds])[:,None]*vis[receivers]
            count+=w;yes+=w*hit;square+=w*hit*hit
    mean=(yes/count.clip(1e-12)).clip(0,1)
    return mean,count,(square/count.clip(1e-12)-mean**2).clip(0)

def channel(mass,p,codes,f,tag,s,tm,touch,targets,supp):
    m,n=tm.shape
    first=(tm==1);core=(tm>0)&(tm<65535)
    start=(tm==2)
    mass[0]=0
    # Aggregate real spikes. The silent terminal readout is explicitly excluded.
    def groups(mask):
        return np.stack([np.bincount(codes[g],minlength=K) for g in mask]).astype('f')
    a=groups(core);base=groups(start);contacts=groups(touch!=0)
    delay=a-base-groups(first)
    P=p.astype('f')/255
    C=supp.astype('f')/255
    seed=codes[s];fi=f[s]
    center=np.stack([np.bincount(codes,weights=x,minlength=K)for x in f.T],1)
    center/=np.linalg.norm(center,axis=1,keepdims=True).clip(1e-12)
    area=P@mass
    total=a.sum(1)
    def flow(g):return (g@P)/g.sum(1,keepdims=True).clip(1)
    den=mass.clip(1)
    dist=P**2@mass;order=np.argsort(dist[1:],kind='stable')+1
    rank=np.zeros(K)
    rank[order]=(np.cumsum(mass[order])-.5*mass[order])/mass.sum()
    z=rank[seed,None]
    mean=flow(a)
    traffic=cv=(a@P.T)/area[None,:].clip(1)
    prim=flow(base);late=flow(delay)
    count=area[seed,None]
    u=P[seed];v=P[:,seed].T
    inputs=dict(bias=np.ones_like(u),rank=2*z-1,density=2*rank-1,
                calibration=2*total[:,None]/(total[:,None]+count).clip(1)-1,
                spread=1-dist[seed,None]/count.clip(1),
                seedcos=fi@center.T,forward=u,reverse=v,mutual=np.sqrt(u*v),
                camera=C[seed],symmetric=np.sqrt(C[seed]*C[:,seed].T),
                direct=prim,delayed=late,flow=mean,reverse_flow=traffic,
                coherence=np.sqrt(mean*traffic),firing=a/den,visit=contacts/den,echo=(a@C)/total[:,None].clip(1),
                broad=(2*z-1)*u,local=(2*z-1)*mean)
    inputs={k:np.broadcast_to(v,u.shape)for k,v in inputs.items()}
    # Individual conditional evidence, evaluated only after address release in the sparse decoder.
    col=codes[targets]
    i=np.arange(m)[:,None]
    state=tm[i,targets]
    recv_cos=np.einsum('ijk,ik->ij',f[targets],fi)
    adj=np.memmap(R/f"stage/{tag.split('_')[0]}.adj",'<u4',mode='r',shape=(n,12))
    positions=adj[targets]
    spikes=tm[np.arange(m)[:,None,None],positions]
    frac=((spikes>0)&(spikes<65535)).mean(-1)
    near=(spikes==2).mean(-1)
    extra=dict(cos_delta=recv_cos-inputs['seedcos'][i,col],
               near_fraction=frac,early_fraction=near,seen=touch[i,targets],first_wave=(state==2).astype('f'))
    return np.stack(list(inputs.values()),axis=2).astype('f'),list(inputs),np.stack(list(extra.values()),axis=2).astype('f'),list(extra),state

@torch.no_grad()
def build_one(st):
    s,t=st;tag=job(*st);dest=L/f'fit/{tag}.npz'
    if dest.exists():return
    tic=time.monotonic()
    code,w,f=readfield(tag);mass=np.bincount(code,minlength=K).astype('d');mass[0]=0
    seeds,tm,touch,rows,weight=select(code,tag)
    raw=support(tag,code,w,mass)
    y,c,v=vote(tag,seeds,rows,code,w)
    x,xlabels,h,hlabels,out=channel(mass,w,code,f,tag,seeds,tm,touch,rows,raw)
    assert np.isfinite(x).all() and np.isfinite(h).all() and np.isfinite(y).all()
    package=dict(rows=rows,wt=weight.astype('f'),y=y.astype('f'),conf=c.astype('f'),var=v.astype('f'),
                 x=x,h=h,code=code[rows[0]],out=out,seeds=seeds)
    cutoff=(h[:,:,3]==0)&(c>0)
    stats=dict(scene=s,teacher=t,x=xlabels,h=hlabels,samples=int(c.size),support=int((c>0).sum()),unknown=int((c==0).sum()),
               never=int(cutoff.sum()),silent_positive=float((y*cutoff*weight).sum()/np.maximum(1,(y*(c>0)*weight).sum())),
               digest={k:sha(v)for k,v in package.items()},support_sha=sha(raw),stimulus=seeds.tolist())
    (J/f'metrics/fits/{tag}.observations.json').write_text(json.dumps(stats,indent=1))
    with dest.with_suffix('.tmp').open('wb')as p:np.savez(p,**package)
    dest.with_suffix('.tmp').replace(dest)
    print(tag,stats['support'],stats['never'],round(stats['silent_positive'],3),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    todo=[(s,t)for t in ['dinov3','radio','sam1','sam2']for s in SCENES]
    with ThreadPoolExecutor(3)as pool:
        tasks=[]
        for st in todo:
            while not trdir(job(*st)).exists():time.sleep(1)
            tasks.append(pool.submit(build_one,st))
        for task in tasks:task.result()

