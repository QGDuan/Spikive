"""Observe original training seeds only. Same seed, same cameras, no fit or labels."""
from triplecheck import *
from time import perf_counter
anchors=['V33','V33NoTime','V33NoLocal']
def times(out,n):
    x=np.full(n,-1,np.int32);x[out['ids']]=out['ticks'];return x
def delta(left,right,n):
    a=times(left,n);b=times(right,n)
    common=(a>=0)&(b>=0)
    return dict(left_only=int(((a>=0)&(b<0)).sum()),right_only=int(((b>=0)&(a<0)).sum()),
        common=int(common.sum()),earlier=int((common&(b<a)).sum()),later=int((common&(b>a)).sum()),
        same_tick=int((common&(b==a)).sum()),sum_abs_shift=int(abs(a[common]-b[common]).sum()))
@t.inference_mode()
def paired(s):
    start=perf_counter();path=V/f'learn/models/{s}.json';cfg=read(path)
    mod=cfg['models'];base=mod['V33'];f=Three(s,cfg)
    assert (mod['V33NoTime']['adapt']==mod['V33NoTime']['fine_adapt']==0.)
    assert (mod['V33NoLocal']['inhibit']==mod['V33NoLocal']['fine_local']==0.)
    assert len(cfg['trace']['starts'])==32
    geo={};weight_err={}
    for arm in anchors:
        m=mod[arm]
        assert m['law']=='negative'and m['angle']=='radius'
        geo[arm]=geometry(f.n,m,f)
        weight_err[arm]=float(np.max(abs(geo[arm][0]-f.prepare(arm))))
        assert weight_err[arm]<1.e-5
    rows=[];digest=hd(path)
    for case in cfg['trace']['starts']:
        seed=case['seed']
        d=f.ctx.query(seed)
        for arm in anchors:
            m=mod[arm]
            outputs,_=f.branches(seed,arm,d)
            if arm=='V33':original=outputs
            part,middle,whole=outputs
            native=operational(f,m,seed,d,arm)
            B,amplitude,debt,errors=exposure(f,m,seed,d,geo[arm])
            small=dict(m,inhibit=m['inhibit']+m['fine_local'],adapt=m['adapt']+m['fine_adapt'])
            for level,out,parent,model,left in [('whole',whole,None,m,original[2]),('middle',middle,whole,m,original[1]),('part',part,middle,small,original[0])]:
                before,curve=observed_curve(parent,out,debt)
                z=exact(out,f.dst,geo[arm][0],B,amplitude,debt,model,before,curve,native)
                if parent is not None:
                    assert (before[out['ids']]<=out['ticks']).all()
                    delayed=int((before[out['ids']]<out['ticks']).sum())
                else:delayed=0
                if arm=='V33':
                    dd=dict(left_only=0,right_only=0,common=len(out['ids']),earlier=0,later=0,same_tick=len(out['ids']),sum_abs_shift=0)
                else:dd=delta(left,out,f.n)
                rows.append(dict(scene=s,arm=arm,source=seed,level=level,model_sha=digest,
                    coefficient_D=model['inhibit']if parent is not None else 0.,coefficient_T=model['adapt']if parent is not None else 0.,
                    coefficient_N=m['neighbors'],nested_delayed=delayed,nested_missing=0,
                    peak_mib=t.cuda.max_memory_reserved()//2**20,weight_error=weight_err[arm],**errors,**z,**dd))
    assert sha(cpu(f.e.token))==cfg['source']['token']and digest==hd(path)
    df=pd.DataFrame(rows)
    dest=T/'paired'
    dest.mkdir(exist_ok=True)
    df.to_csv(dest/f'{s}.csv',index=False,mode='x')
    print(s,len(df),df.touched.sum(),df.sign_error.sum(),df.history_error.sum(),df.peak_mib.max(),round(perf_counter()-start,2),flush=True)
if __name__=='__main__':
    setup()
    scenes=['d_kitchen']+[s for s in all_scenes if s!='d_kitchen']
    for scene in sys.argv[1:]or scenes:
        if not (T/f'paired/{scene}.csv').exists():paired(scene)
        t.cuda.empty_cache()

