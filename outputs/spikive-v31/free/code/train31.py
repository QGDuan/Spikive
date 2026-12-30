"""Frozen-encoder single-source training. Every proposal is an actual sparse stimulation."""
from learn31 import *
def acquire(e,models,policy,ctx,dst,pass_id,seedcount,limit):
    a,b=ctx
    a.policy=b.policy=policy
    rng=np.random.default_rng(310407+pass_id)
    pool=np.flatnonzero(cpu(a.visible&b.visible))
    seeds=rng.choice(pool,size=seedcount,replace=False)
    m=init(a)if models is None else models
    u,info=gather(a,b,dst,seeds[::2],m,rng,limit,'launch')
    v,log=gather(b,a,dst,seeds[1::2],m,rng,limit,'launch')
    r={}
    for k in u:
        x=t.cat([u[k],v[k]]);r[k]=x.double()if x.dtype==t.float32 or k=='lag'else x
    score=logit(gpu(np.array([m[k]for k in KEYS])),r)
    mismatch=(score>=0)!=r['fired']
    assert not mismatch.any() or score[mismatch].abs().max()<1.e-5
    assert (r['count'][r['tick']==1]==1).all()
    meta=dict(seedcount=seedcount,limit=limit,policy=policy,proposal=m,seeds=info+log,mismatch=int(mismatch.sum()),
         rows=len(score),first=int((r['tick']==1).sum()),history=int((r['lag']>0).sum()))
    return r,meta
def rounds(e,policy,ctx,dst,full):
    with t.no_grad():r,meta=acquire(e,None,policy,ctx,dst,0,32,320)
    first=fit(r,'Compress');first['policy']=policy
    del r
    with t.no_grad():r,meta2=acquire(e,first['parameters'],policy,ctx,dst,1,48,384)
    models={'OnePass':first}
    for mode in (('Compress','NoLaunch','NoScale','Core','NoGain','Balanced')if full else ('Compress','Balanced')):
        f=fit(r,mode);f.update(policy=policy);models[mode]=f
    return models,[meta,meta2]
def process(s,policy,dest,full=True,default='Compress'):
    start=time.perf_counter()
    with t.no_grad():
        e=scene(s);R=statistics(e)
        a=Context(e,R,A);b=Context(e,R,H)
    models,metadata=rounds(e,policy,(a,b),cpu(e.g),full)
    assert not e.token.requires_grad and sha(cpu(e.token))==e.lock['token']
    result=dict(scene=s,source=e.lock,models=models,default=default,trace=metadata,seconds=time.perf_counter()-start,
         MiB=t.cuda.max_memory_reserved()//2**20)
    save(dest/f'{s}.json',result)
    print(s,policy,np.round(list(models[default]['parameters'].values()),3),[k['first']for k in metadata],[k['mismatch']for k in metadata],
          round(result['seconds'],3),result['MiB'],flush=True)
if __name__=='__main__':
    setup()
    for s in (sys.argv[4:]or all_scenes):
        process(s,sys.argv[2],U/'work'/sys.argv[1],full=True,default=sys.argv[3])
        t.cuda.empty_cache()
