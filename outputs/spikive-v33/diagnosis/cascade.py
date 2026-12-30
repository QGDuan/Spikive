"""Cold coefficient deletion and partial coefficient substitution. No refits, labels or new stimuli."""
from paired import *
def scenarios(m,a,b):
    for group,trained,keep,disable in [('V33NoTime',a,('inhibit','fine_local'),('adapt','fine_adapt')),
                                      ('V33NoLocal',b,('adapt','fine_adapt'),('inhibit','fine_local'))]:
        u=dict(m)
        for k in disable:u[k]=0.
        yield group,'delete',dict(u)
        for k in keep:u[k]=trained[k]
        yield group,'swap',dict(u)
@t.inference_mode()
def full(s):
    start=perf_counter();path=V/f'learn/models/{s}.json';cfg=read(path)
    mod=cfg['models'];base=mod['V33'];f=Three(s,cfg)
    force=f.prepare('V33')
    scenarios_=list(scenarios(base,mod['V33NoTime'],mod['V33NoLocal']))
    prev=pd.read_csv(T/f'paired/{s}.csv').query("arm=='V33'").set_index(['source','level'])
    rows=[];digest=hd(path)
    assert prev.model_sha.eq(digest).all()
    rt=read(V/f'runtime/{s}.json')
    assert rt['source']==cfg['source'] and rt['models']['V33']==base
    for case in cfg['trace']['starts']:
        seed=case['seed'];d=f.ctx.query(seed);original,_=f.branches(seed,'V33',d)
        for arm,change,m in scenarios_:
            part,middle,whole=f.ctx.run(seed,m,force,f.dst,d)[0]
            assert all(np.array_equal(whole[k],original[2][k])for k in ('ids','ticks','needs'))
            for level,out,parent,left in [('middle',middle,whole,original[1]),('part',part,middle,original[0])]:
                rec=prev.loc[(seed,level)]
                assert len(left['ids'])==rec.reported_active and int(left['needs'].sum())==rec.reported_history
                dd=delta(left,out,f.n)
                assert dd['common']+dd['left_only']==len(left['ids'])
                assert dd['common']+dd['right_only']==len(out['ids'])
                rows.append(dict(scene=s,arm=arm,source=seed,level=level,change=change,model_sha=digest,
                       history=int(out['needs'].sum()),peak_mib=t.cuda.max_memory_reserved()//2**20,**dd))
    assert sha(cpu(f.e.token))==cfg['source']['token']and digest==hd(path)
    df=pd.DataFrame(rows)
    dest=T/'cascade';dest.mkdir(exist_ok=True)
    df.to_csv(dest/f'{s}.csv',index=False,mode='x')
    print(s,len(df),df.peak_mib.max(),round(perf_counter()-start,2),flush=True)
if __name__=='__main__':
    setup()
    for scene in sys.argv[1:]or all_scenes:
        if not (T/f'cascade/{scene}.csv').exists():full(scene)
        t.cuda.empty_cache()

