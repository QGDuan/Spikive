"""Independently audit cascaded populations, without simulating from projected masks or predictions."""
from check33 import *
from tri import Three
from native import operational,exact
def observed_curve(parent,out,debt):
    if parent is None:return None,None
    clock=np.full(len(debt),np.iinfo('i4').max,dtype=np.int32)
    clock[parent['ids']]=parent['ticks']
    return clock,reference_clock(parent,out,debt)
@t.inference_mode()
def check(s,stage,arm):
    path=V/f'{stage}/models/{s}.json'
    cfg=read(path);m=cfg['models'][arm]
    if stage=='learn':
        rtpath=V/f'runtime/{s}.json'
        rt=read(rtpath)
        assert cfg['source']==rt['source'] and m==rt['models'][arm]
    assert m['law']=='negative'and m['angle']=='radius'
    f=Three(s,cfg)
    geom=geometry(f.n,m,f);W=geom[0]
    error=float(np.max(abs(W-f.prepare(arm))))
    assert error<1.e-5
    records=[];seeds=cfg['trace']['starts']
    assert len(seeds)==32
    small=dict(m,inhibit=m['inhibit']+m['fine_local'],adapt=m['adapt']+m['fine_adapt'])
    for case in seeds:
        seed=case['seed']
        (part,middle,whole),d=f.branches(seed,arm)
        native=operational(f,m,seed,d,arm)
        B,amplitude,debt,errors=exposure(f,m,seed,d,geom)
        for label,out,gate,model in [('whole',whole,None,m),('middle',middle,whole,m),('part',part,middle,small)]:
            before,curve=observed_curve(gate,out,debt)
            z=exact(out,f.dst,W,B,amplitude,debt,model,before,curve,native)
            if gate is not None:
                assert (before[out['ids']]<=out['ticks']).all()
                nr_delayed=int((before[out['ids']]<out['ticks']).sum())
                nc_forbidden=int((before[out['ids']]==np.iinfo('i4').max).sum())
                assert nc_forbidden==0
            else:nr_delayed=nc_forbidden=0
            records.append(dict(scene=s,arm=arm,source=seed,level=label,model_sha=hd(path),
                coefficient_D=model['inhibit']if gate is not None else 0.,coefficient_T=model['adapt']if gate is not None else 0.,
                coefficient_N=m['neighbors'],nested_delayed=nr_delayed,nested_missing=nc_forbidden,
                peak_mib=t.cuda.max_memory_reserved()//2**20,weight_error=error,**errors,**z))
    assert sha(cpu(f.e.token))==cfg['source']['token']
    dest=T/f'{stage}-{arm}-native';dest.mkdir(exist_ok=True)
    data=pd.DataFrame(records)
    data.to_csv(dest/f'{s}.csv',index=False,mode='x')
    print(s,len(records),data.touched.sum(),data.sign_error.sum(),data.history_error.sum(),data.peak_mib.max(),flush=True)
if __name__=='__main__':
    setup()
    stage,arm=sys.argv[1:3]
    assert stage in ('learn','triple')
    for s in sys.argv[3:]or all_scenes:
        if not (T/f'{stage}-{arm}-native/{s}.csv').exists():check(s,stage,arm)
        t.cuda.empty_cache()

