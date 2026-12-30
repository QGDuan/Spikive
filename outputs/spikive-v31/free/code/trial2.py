from learn31 import *
def train2(s,tag,choices):
    start=time.perf_counter()
    with t.no_grad():
        e=scene(s);R=statistics(e)
    fits={}
    for pol in choices:
        with t.no_grad():
            r,details,m=train_rows(e,R,None,0,seeds=32,limit=384,policy=pol,early=True)
            score=logit(gpu(np.array([m[k]for k in KEYS])),r)
            mismatch=(score>=0)!=r['fired']
            assert not mismatch.any() or score[mismatch].abs().max()<1.e-5
        for mode in ('Core','Compress'):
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
        train2(s,'trial2',['Local','Excess','Spectrum','Contrastive']);t.cuda.empty_cache()
