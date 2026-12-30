"""Independent all-training-camera V33 arrival observer. No holdout rows or label-based data."""
from pathlib import Path
import numpy as np,sys,ctypes as ct,hashlib,os,json
T=Path(__file__).resolve().parent
V=T.parent
def guard(event,args):
    if event!='open'or not isinstance(args[0],str):return
    f=Path(args[0]).absolute()
    if args[2]&(os.O_WRONLY|os.O_RDWR):
        if '/outputs/'in str(f)and not f.is_relative_to(T):raise PermissionError(f)
    elif f.is_relative_to(V):
        part=f.relative_to(V).parts
        if part[0]not in ('code','explore','triple','diagnosis','learn','runtime','lock.json','release.json'):raise PermissionError(f)
        if part[0]in ('explore','triple','learn')and part[1]not in ('models','config.json'):raise PermissionError(f)
    elif ('/outputs/'in str(f)or'/Spikive/'in str(f))and any(z in str(f)for z in ('/judge/','/references/','/predictions/','/masked/','/features32/','/studio/')):raise PermissionError(f)
sys.addaudithook(guard)
sys.path.insert(0,str(V/'code'))
from brain import t,Dual,sha,cpu,gpu,read,hd,all_scenes
import pandas as pd
ffi=ct.CDLL(str(T/'observer33.so')).check33
ffi.argtypes=2*[ct.c_int]+12*[ct.c_void_p];ffi.restype=ct.c_int
names='edges touched withheld would_jump eligible fired sign_error hard_error margin history history_error history_hard previous local_stop adaptation_stop both_stop if_whole_history temporal_sum gap_sum gap_max first later_stop'.split()
def setup():
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(3600*2**20/t.cuda.get_device_properties(0).total_memory)
    t.backends.cuda.matmul.allow_tf32=False
def ptr(a):
    if a is None:return None
    assert a.flags.c_contiguous and a.dtype in (np.dtype('i4'),np.dtype('u1'),np.dtype('f8'))
    return a.ctypes.data
def invoke(out,graph,W,B,amp,debt,m,permitted,wholecurve):
    live=permitted is not None
    params=np.array([m['G'],m['rho'],m['launch'],m['inhibit']if live else 0.,m['adapt']if live else 0.],dtype='f8')
    counters=np.zeros(len(names),dtype='f8')
    ret=ffi(len(B),len(out['ids']),*map(ptr,(graph,W,amp,B,debt,out['ids'],out['ticks'],out['needs'],permitted,wholecurve,params,counters)))
    assert ret==0,ret
    stats=dict(zip(names,counters))
    stats['reported_history']=int(out['needs'].sum())
    stats['reported_active']=len(out['ids'])
    stats['depth']=int(out['ticks'][-1])
    assert stats['hard_error']==stats['history_hard']==0,stats
    return stats
def geometry(n,m,f):
    e=f.e;ctx=f.ctx
    x=e.x.double();links=ctx.link.double();shared=ctx.shared.double()
    conductance=(links*m['edge']+shared*m['crossW']).sigmoid()
    W=t.empty_like(conductance)
    for i in range(0,n,8192):
        sub=slice(i,i+8192)
        R=x[e.g[sub]]-x[sub,None,:];R/=R.norm(dim=2,keepdim=True).clamp_min(1.e-12)
        K=(1.+(R@R.transpose(-1,-2)).clamp(-1.,1.)).pow(3)
        W[sub]=(K*conductance[sub,None,:]).sum(-1)/K.sum(-1)
    observed=links>-2;nonempty=observed.any(1)
    smooth=(links*observed).sum(1)/observed.sum(1).clamp_min(1)
    surface=(smooth-smooth[nonempty].mean()).clamp_max(0.)*nonempty
    return cpu(W),smooth,surface,nonempty
def exposure(f,m,seed,d,geo):
    e=f.e;ctx=f.ctx
    W,smooth,surface,nonempty=geo
    x=d['x'].double();c=d['c'].double();sd=ctx.sd.double()
    obs=e.obs[seed];ix=obs[obs>=0]
    angle=(ctx.R[ix,1].double().mean()*sd) if len(ix)else 0.
    assert abs(float(angle-d['span']))<1.e-6
    local=t.empty_like(x)
    for i in range(0,len(x),65536):
        sl=slice(i,i+65536);neigh=x[e.g[sl]];ok=neigh>-2
        local[sl]=t.where(ok.any(1),(neigh*ok).sum(-1)/ok.sum(-1).clamp_min(1),x[sl])
    valid=(x>-2)&ctx.visible
    debt=(smooth-local).clamp_min(0.)
    debt=(debt/(debt+sd))*(valid&nonempty)
    debt[seed]=0.
    near=(local-x)*valid
    bias=m['b']+m['pair']*(x-c)+m['context']*d['z'].double()+m['crossB']*d['cross'].double()
    bias+=m['span']*angle+m['surface']*surface+m['neighbors']*near
    bias[~ctx.visible]=-1000.
    if not bool(ctx.visible[seed]):bias.fill_(-1000.)
    amp=(x*m['emit']).sigmoid()
    errors=dict(debt_error=float((debt-d['debt']).abs().max()),mean_error=float((near-d['near']).abs().max()))
    assert max(errors.values())<1.e-5,errors
    return cpu(bias),cpu(amp),cpu(debt),errors
def reference_clock(a,b,debt):
    ids=a['ids'];ticks=a['ticks'];horizon=2+max(ticks[-1],b['ticks'][-1])
    nb=np.bincount(ticks,minlength=horizon).cumsum()
    total=np.bincount(ticks,weights=debt[ids],minlength=horizon).cumsum()
    return np.r_[0.,total/np.maximum(nb,1)]
@t.inference_mode()
def run(s,stage,arm):
    cfgfile=V/f'{stage}/models/{s}.json';cfg=read(cfgfile)
    if stage=='learn':
        runtime=read(V/f'runtime/{s}.json')
        assert cfg['source']==runtime['source']and cfg['models'][arm]==runtime['models'][arm]
    m=cfg['models'][arm]
    assert m['law']=='negative'and m['angle']=='radius'
    f=Dual(s,cfg)
    geo=geometry(f.n,m,f);W=geo[0]
    err=np.max(abs(W-f.prepare(arm)))
    assert err<1.e-5,err
    records=[]
    starts=cfg['trace']['starts']
    assert len(starts)==32
    for case in starts:
        seed=case['seed']
        coarse,fine,d=f.pair(seed,arm)
        b,amp,debt,diffs=exposure(f,m,seed,d,geo)
        permit=np.full(f.n,np.iinfo('i4').max,'i4')
        permit[coarse['ids']]=coarse['ticks']
        old=reference_clock(coarse,fine,debt)
        for label,out,permission,curve in [('whole',coarse,None,None),('fine',fine,permit,old)]:
            m1=invoke(out,f.dst,W,b,amp,debt,m,permission,curve)
            records.append(dict(scene=s,arm=arm,source=seed,level=label,model_sha=hd(cfgfile),
                coefficient_D=m['inhibit'],coefficient_T=m['adapt'],coefficient_N=m['neighbors'],
                peak_mib=t.cuda.max_memory_reserved()//2**20,weight_error=err,**diffs,**m1))
    assert sha(cpu(f.e.token))==cfg['source']['token']
    frame=pd.DataFrame(records)
    folder=T/stage;folder.mkdir(exist_ok=True)
    frame.to_csv(folder/f'{s}.csv',index=False,mode='x')
    print(s,len(frame),frame.touched.sum(),frame.sign_error.sum(),frame.history_error.sum(),frame.peak_mib.max(),flush=True)
if __name__=='__main__':
    setup()
    stage,arm=sys.argv[1:3]
    assert stage in ('learn','explore')
    for s in sys.argv[3:] or all_scenes:
        if not (T/f'{stage}/{s}.csv').exists():run(s,stage,arm)
        t.cuda.empty_cache()

