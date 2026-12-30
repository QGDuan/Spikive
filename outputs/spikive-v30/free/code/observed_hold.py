"""Post-seal diagnostic of missing physical reference values. No annotations or scored data."""
from hold import *
from observed import Observed, valid_reference
CORRECTED=U/'qa/freeze-observed.json'
KEY='V30Observed'

def manifest():
    paths=['code/observed.py','code/observed_hold.py','code/observed_session.py',
           'code/diagnose30.py','qa/support.csv','qa/freeze.json','qa/predictions.json','qa/extra.json']
    return {k:hd(U/k)for k in paths}
def seal_new():
    assert not CORRECTED.exists()
    assert hashes()==read(STAMP)['sha256']
    # An exact -1 observation should continue to count. All missing rows use the valid population.
    v=t.tensor([[-2.,-2.,-2.],[-2.,0.,.5],[-2.,-.5,-2.],[-1.,-1.,1.]])
    x,p,n=valid_reference(v,t.ones(4,dtype=t.bool))
    assert n.tolist()==[0,2,1,3] and t.allclose(x,t.tensor([(.25-.5-1/3)/3,.25,-.5,-1/3]))
    try:valid_reference(v[:1],t.ones(1,dtype=t.bool))
    except RuntimeError:pass
    else:raise AssertionError('missing-only population')
    save(CORRECTED,dict(frozen=datetime.now(timezone.utc).isoformat(),original=hd(STAMP),
          policy='Exploratory implementation fix after inspecting unlabeled response counts. Exclude sentinel -2 from rival averages, impute empty rows with population of observed-row means. Same Tied W/B, all training and operating parameters unchanged.',
          arms={KEY:'V30'},sha256=manifest()))
    print('sealed',hd(CORRECTED),flush=True)

@t.inference_mode()
def run():
    assert hashes()==read(STAMP)['sha256'] and read(CORRECTED)['sha256']==manifest()
    groups={}
    for arm,group in [('observed','predictions'),('observed-extra','extra')]:
        p=U.parent/'judge'/('seeds.json'if group=='predictions' else 'extra/seeds.json')
        points=read(p)
        assert hd(p)==read(U/f'qa/{group}.json')['seedsha']
        groups[arm]=(points,hd(p))
        (U/arm).mkdir(exist_ok=True)
    gpu_setup()
    for s in all_scenes:
        ms=now()
        f=Observed(s)
        ms=now()-ms
        for group,(queries,seedhash)in groups.items():
            if not queries.get(s):continue
            rows=[];out=[]
            for q,seed in enumerate(queries[s]):
                tic=now()
                r=f.one(seed,'V30')
                elapsed=now()-tic
                ids=r['ids']
                x=pack(ids,f.n)
                out.append(x)
                rows.append(dict(q=q,seed=seed,method=KEY,fired=len(ids),ticks=int(r['ticks'][-1]),updates=r['updates'],
                                 rivals=int(f.present[seed]),wide=float(f.wide[seed]),population=float(f.pop),
                                 events=r['events'],cross=int(r['needs'].sum()),seen=int(r['seen'].sum()),blocked=int(r['block'].sum()),
                                 retained=r['rho'],scale_z=r['scale_z'],observed=r['observed'],sha=sha(ids),packed=sha(x),
                                 propagate_ms=r['propagate_ms'],query_ms=elapsed))
            a=np.stack(out)
            path=U/group/f'{s}.npz'
            with path.with_suffix('.part').open('wb')as h:np.savez_compressed(h,**{KEY:a})
            meta=dict(scene=s,n=f.n,xyz=f.e.lock['xyz'],token=f.e.lock['token'],freeze=hd(CORRECTED),seeds=seedhash,
                      count=len(rows),build_ms=ms,reserved_MiB=t.cuda.max_memory_reserved()//2**20,arrays={KEY:sha(a)},events=rows)
            save(U/f'metrics/{group}/{s}.json',meta)
            path.with_suffix('.part').replace(path)
            print(group,s,len(rows),flush=True)
        assert sha(cpu(f.e.token))==f.e.lock['token']
        del f
        t.cuda.empty_cache()
    assert hashes()==read(STAMP)['sha256'] and read(CORRECTED)['sha256']==manifest()
    for g,(pts,k)in groups.items():
        save(U/f'qa/{g}.json',dict(seedsha=k,freeze=hd(CORRECTED),count=sum(map(len,pts.values())),
            sha256={s:hd(U/f'{g}/{s}.npz')for s,v in pts.items()if v}))
if __name__=='__main__':
    if sys.argv[1]=='seal':seal_new()
    elif sys.argv[1]=='export':run()
