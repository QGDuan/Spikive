"""Read out a firing population at three resolutions without projecting a binary mask."""
from tri import *
from collections import defaultdict
features=('bias','near_context','dispersion','novelty','radial','energy','peak','local','mid','shape','contrast','effective','whole_count')
segment=('confidence','preference','direct','persistent','absolute','tension','drift','spread','known','coverage','log_count','turns','fresh')
def situation(c,d,seed):
    # Native responses only; each of the 15 cameras has 4096 addresses.
    obs=c.e.obs[seed];valid=(obs>=0)&(c.cams!=0)
    table=c.e.tab.reshape(-1,4096)[obs.clamp_min(0)].relu().square()
    table.scatter_(1,(obs%4096).long().reshape(-1,1),0.)
    mass=table.square().sum(1)
    m2=table.sum(1);m4=mass
    robust=lambda x:(x*valid).sum()/valid.sum().clamp_min(1)
    lens=t.stack([d['c'],d['alt'],c.sd,d['z'],*(d['angles']/c.sd),robust(m4.log1p()),robust((m2.square()/m4.clamp_min(1.e-9)).log1p()),robust(m2.log1p())])
    return lens
def rowbank(c,d,seed):
    a=(d['x']-d['alt'])/c.sd
    b=(d['x']+d['near']-d['alt'])/c.sd
    return t.stack([d['cross'],t.tanh(a),a,t.tanh(b),d['x'],d['debt'],d['near']/c.sd,d['x'].square()],1)
def unique_stats(c,seed,order,groups):
    # Scalar count of distinct *native addresses*, normalized by available cameras.
    src=c.e.obs[seed]
    avail=(src>=0)&(c.cams!=0)
    g=c.e.obs[order]
    known=(g>=0)&avail
    lookup=t.full((61441,),3,device='cuda',dtype=t.int32)
    r=t.where(known,g,61440)
    lookup.scatter_reduce_(0,r.flatten().long(),groups[:,None].expand(-1,15).flatten(),reduce='amin',include_self=True)
    vals=lookup[:61440].reshape(15,4096)
    counts=t.stack([(vals<=j).sum(1) for j in range(3)])
    return (counts.float().log1p()*avail).sum(1)/avail.sum().clamp_min(1)
def describe(c,seed,d,heads,bank=None,initial=None):
    if bank is None:bank=rowbank(c,d,seed)
    if initial is None:initial=situation(c,d,seed)
    order=gpu(heads[2]['ids'])
    # An address in multiple tiers belongs to its first tier.
    tier=t.full((c.e.n,),2,device='cuda',dtype=t.int32)
    tier[gpu(heads[1]['ids'])]=1
    tier[gpu(heads[0]['ids'])]=0
    g=tier[order]
    scope=unique_stats(c,seed,order,g)
    valid=d['known'][order].float()
    data=bank[order]
    template=t.stack([(g==j).float() for j in range(3)])
    weights=template*valid
    count=weights.sum(1,keepdim=True)
    avg=weights@data/count.clamp_min(1.)
    avg[:,7]=(avg[:,7]-avg[:,4].square()).clamp_min(0.).sqrt()
    out=t.cat([initial,avg.flatten(),(count[:,0]/template.sum(1).clamp_min(1.)),scope])
    arr=cpu(out).astype(float)
    assert np.isfinite(arr).all()
    res=dict(zip(features,arr[:len(features)]))
    for j,n in enumerate(names):
        def put(k,v):res[n+'_'+k]=v
        for k,v in zip(segment[:8],arr[13+j*8:13+(j+1)*8]):put(k,v)
        put('known',arr[-6+j]);put('coverage',arr[-3+j])
        put('log_count',float(np.log(len(heads[j]['ids'])/c.e.n)))
        put('turns',float(np.log1p(heads[j]['ticks'][-1])))
        put('fresh',float(heads[j]['needs'].mean()))
    return res
columns=list(features)+[n+'_'+k for n in names for k in segment]

