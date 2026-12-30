"""Camera-disjoint stability of local contrast on real arrival prefixes. No decisions or evaluation are used."""
from history import *
from fit32c import probe,prefix
def groupmean(x,k,mask):
    return t.segment_reduce(x*mask,'sum',lengths=k)/t.segment_reduce(mask.float(),'sum',lengths=k).clamp_min(1)
def groupedge(E,k,valid):
    return t.segment_reduce(E*valid,'sum',lengths=k)/t.segment_reduce(valid.float(),'sum',lengths=k).clamp_min(1)
def describe(e,ctx,seed,y,rows,pre,post,age,k):
    q=y['x'];neigh=e.g[rows]
    good=ctx.visible[neigh]&(q[neigh]>-2)&(ctx.link[rows]>-2)
    ave=lambda x:(x*good).sum(1)/good.sum(1).clamp_min(1)
    own=ave(ctx.link[rows]);alt=ave(q[neigh])
    mean=own-alt
    # Require triple physical co-visibility and exclude trivial receiver/seed token copies.
    angles=t.tensor([u for u in range(15)if (1<<u)&ctx.sub],device='cuda')
    obs=e.obs
    src=obs[seed,angles]
    dst=obs[rows][:,angles]
    xy=obs[neigh][:,:,angles]
    support=(src>=0)&(dst>=0)
    tri=support[:,None,:]&(xy>=0)&(xy!=dst[:,None,:])&(xy!=src)
    local=e.tab[angles,dst[:,None,:]%4096,xy%4096]
    other=e.tab[angles,src%4096,xy%4096]
    sim=e.tab[angles,src%4096,dst%4096]
    nv=tri.sum((1,2));strict=((local-other)*tri).sum((1,2))/nv.clamp_min(1)
    fwd=obs[pre][:,angles];rcv=obs[post][:,angles]
    ok=(fwd>=0)&(rcv>=0)&(src>=0)
    ec=e.tab[angles,fwd%4096,rcv%4096]
    ea=e.tab[angles,src%4096,fwd%4096]
    eb=e.tab[angles,src%4096,rcv%4096]
    n=ok.sum(1);mask=n>0
    mv=lambda x:(x*ok).sum(1)/n.clamp_min(1)
    edge=lambda x:groupedge(mv(x),k,mask)
    edge0=lambda x:groupedge(mv(x),k,mask&(age==0))
    edge1=lambda x:groupedge(mv(x),k,mask&(age>0))
    return dict(query=q[rows],own=own,outward=alt,local_gap=mean,cross=y['cross'][rows],strict_gap=strict,n=nv,
       d_edge=edge(ea-eb),direct=edge(ec),aff=edge(ec-ea),remote=edge(ec-eb),agree=edge(ea*eb),src=edge(ea),
       start=edge1(ea-eb),late=edge0(ea-eb),earlyEdge=edge1(ec),lateEdge=edge0(ec),
       neutral=groupedge(mask.float(),k,mask),history=groupedge(mask.float(),k,mask&(age>0)),last=groupedge(mask.float(),k,mask&(age==0)))
@t.no_grad()
def record(s):
    e=scene(s);R=apertures(e);a=Angular(e,R,A);b=Angular(e,R,H)
    p=probe(a);rng=np.random.default_rng(310407);dst=cpu(e.g)
    ids=rng.choice(np.flatnonzero(cpu(a.visible&b.visible)),32,replace=False)
    # Match the archived starting rows only, never consume a fitted parameter or the result of any segmentation.
    expected=read(base/f'refine/models/{s}.json')['trace']['starts']
    assert [int(z)for z in np.r_[ids[::2],ids[1::2]]]==[z['seed']for z in expected]
    out=[]
    for c,v,arr in [(a,b,ids[::2]),(b,a,ids[1::2])]:
        w=c.weights(p);shared=cpu(c.visible&v.visible)
        for seed in arr.tolist():
            launch,inputs=c.respond(seed,p,w,dst)
            seen=launch['seen'].astype(bool)&shared;seen[seed]=False
            first=dst[seed][seen[dst[seed]]];seen[first]=False
            rest=np.flatnonzero(seen)
            other=rng.choice(rest,min(320-len(first),len(rest)),replace=False)
            selected=np.r_[first,other]
            pre,post,age,k,_,ts=prefix(e.n,dst,launch,selected,len(first)+len(other)//2)
            params=tuple(map(gpu,(selected,pre,post,age,k)))
            d=describe(e,c,seed,inputs,*params);f=describe(e,v,seed,v.query(seed),*params)
            data={**d,**{'o_'+name:val for name,val in f.items()}}
            out.append(pd.DataFrame(dict(seed=seed,side=c.sub,tick=ts,count=k,**{key:cpu(val)for key,val in data.items()})))
    assert sha(cpu(e.token))==e.lock['token']
    df=pd.concat(out,ignore_index=True)
    assert len(df)==sum(q['taken']for q in expected)
    df.to_csv(T/f'work/{s}.csv.gz',index=False,compression='gzip')
    print(s,len(df),df[['query','local_gap','strict_gap','o_query','o_local_gap','o_strict_gap']].corr().round(3).values[[0,1,2],[3,4,5]],t.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    setup()
    for s in ('d_kitchen',*sorted(set(all_scenes)-{'d_kitchen'})):
        if not(T/f'work/{s}.csv.gz').exists():record(s)
        t.cuda.empty_cache()

