"""On the exact training seed list only, rerun all 15 train cameras with/without surface current.
These are controlled counterfactuals at fixed learned coefficients, not a refit and not a scored experiment."""
from audit import *
from fit32b import ALL
@t.no_grad()
def play(s,lock):
    src=T/f'runtimeB/{s}.json';other=T/f'retrain/models/{s}.json'
    assert digest(src)==lock['runtime'][s]and digest(other)==lock['archive'][s]
    cfg=read(src);archive=read(other)
    m=cfg['models']['V32B'];assert m==archive['models']['V32B']and m['law']=='negative'
    e=scene(s);assert e.lock==cfg['source']==archive['source']
    ctx=Integrator(e,scales(e),ALL)
    w=ctx.weights(m);dst=cpu(e.g)
    n=dict(m,surface=0.)
    traces=archive['trace']['starts'];assert len(traces)==32
    records=[]
    for spec in traces:
        seed=spec['seed']
        active,_=ctx.respond(seed,m,w,dst)
        loose,_=ctx.respond(seed,n,w,dst)
        a=active['ids'];b=loose['ids']
        assert seed==a[0]==b[0]
        overlap=len(np.intersect1d(a,b,assume_unique=True))
        records.append(dict(scene=s,seed=seed,active=len(a),bare=len(b),shared=overlap,
            only_active=len(a)-overlap,only_bare=len(b)-overlap,
            active_first=int((active['ticks']==1).sum()),bare_first=int((loose['ticks']==1).sum()),
            active_final=int(active['ticks'][-1]),bare_final=int(loose['ticks'][-1]),
            active_hash=sha(a),bare_hash=sha(b),seen=int(active['seen'].sum()),
            no_surface_seen=int(loose['seen'].sum()),blocked=int(active['block'].sum()),
            no_surface_blocked=int(loose['block'].sum())))
    assert sha(cpu(e.token))==e.lock['token']
    print(s,sum(r['active']for r in records),sum(r['bare']for r in records),t.cuda.max_memory_reserved()//2**20,flush=True)
    with (D/f'work/{s}.all15.json').open('x')as f:json.dump(records,f)
if __name__=='__main__':
    t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(2910*2**20/t.cuda.get_device_properties(0).total_memory)
    t.backends.cuda.matmul.allow_tf32=False
    lock=read(T/'lockB.json')
    for s in all_scenes:
        if not (D/f'work/{s}.all15.json').is_file():play(s,lock);t.cuda.empty_cache()
    rec=[r for s in all_scenes for r in read(D/f'work/{s}.all15.json')]
    frame=pd.DataFrame(rec)
    assert len(frame)==896 and frame.scene.nunique()==28 and (frame.active-frame.only_active==frame.shared).all()
    frame.to_csv(D/'all15.csv',index=False,mode='x')
