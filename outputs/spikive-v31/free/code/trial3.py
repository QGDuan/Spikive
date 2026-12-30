from learn31 import *
def test3(s,tag,modes,seedcount=32,cap=384):
    start=time.perf_counter()
    with t.no_grad():
        e=scene(s);R=statistics(e)
        pre=Context(e,R,A);alt=Context(e,R,H)
        common=cpu(pre.visible&alt.visible);dst=cpu(e.g)
        m=init(pre)
    fits={}
    for pol in modes:
        pre.policy=alt.policy=pol
        rng=np.random.default_rng(310407)
        qs=rng.choice(np.flatnonzero(common),size=seedcount,replace=False)
        with t.no_grad():
            a,info=gather(pre,alt,dst,qs[::2],m,rng,cap,True)
            b,j=gather(alt,pre,dst,qs[1::2],m,rng,cap,True)
            r={}
            for k in a:
                x=t.cat([a[k],b[k]]);r[k]=x.double()if x.dtype==t.float32 or k=='lag'else x
            del a,b
            score=logit(gpu(np.array([m[k]for k in KEYS])),r)
            mismatch=(score>=0)!=r['fired']
            assert not mismatch.any()or score[mismatch].abs().max()<1.e-5
        for mode in modes[pol]:
            name=pol+mode
            f=fit(r,mode);f.update(policy=pol)
            fits[name]=f
            print(s,name,np.round(list(f['parameters'].values()),3),f['rows'],round(f['pred_positive'],3),flush=True)
        del r
    assert sha(cpu(e.token))==e.lock['token']
    save(U/f'work/{tag}/{s}.json',dict(scene=s,source=e.lock,models=fits,default=next(iter(fits)),probe=m,
        seconds=time.perf_counter()-start,MiB=t.cuda.max_memory_reserved()//2**20))
if __name__=='__main__':
    setup()
    for s in SCENES:
        test3(s,'trial3',{'Spectrum@'+k:('Compress',)for k in ['Global','Dual','Residual','Symmetric','Ambient']})
        t.cuda.empty_cache()
