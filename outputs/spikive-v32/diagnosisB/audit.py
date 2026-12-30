"""V32B independent replay. Archives, native train cameras and physical seed traces only.
No encoder update, loss minimization, classifier, held point, historical segmentation, score or mask.
To prevent accidental reruns, write each scene once in a local private folder."""
from pathlib import Path
import sys,os,json,hashlib
D=Path(__file__).resolve().parent
T=D.parent
def guard(event,args):
    if event!='open' or not isinstance(args[0],str):return
    path=Path(args[0]).absolute()
    if args[2]&(os.O_WRONLY|os.O_RDWR):
        if '/outputs/'in str(path) and not path.is_relative_to(D):raise PermissionError(path)
    elif path.is_relative_to(T):
        parts=path.relative_to(T).parts
        if parts[0] not in {'code','diagnosisB','lockB.json','retrain','runtimeB'}:raise PermissionError(path)
        if parts[0]=='retrain'and parts[1]not in {'config.json','models'}:raise PermissionError(path)
    elif ('/outputs/'in str(path)or'/Spikive/'in str(path))and any(k in str(path)for k in
        ('/judge/','/references/','/predictions/','/old/','/dev/','/policy/','/study/','/receiver/','/data10/','/masked/','/features32/')):
        raise PermissionError(path)
sys.addaudithook(guard)
sys.path.insert(0,str(T/'code'))
import numpy as np,pandas as pd
from fit32b import Integrator,contrast,forward,traces,t,read,scene,scales,keys,A,H,all_scenes,gpu,cpu,sha,probe
from branch import branch
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def activated(r,m):
    expected=branch(r['surface'],r['src_surface'],r['cross'],m['law'])
    assert t.allclose(expected,contrast(r['surface'],r['src_surface'],r['cross'],m['law']),atol=1.e-12,rtol=1.e-12)
    if m['law']!='linear':assert expected.max()<=1.e-7
    return dict(r,surface=expected)
def vector(m):
    return gpu(np.array([m[k]for k in keys],dtype=np.float64))
def inspect_fit(r,m,fit):
    # Rebuild the objective from the alternate cameras and the frozen parameter vector.
    # The main model keeps all signal channels. Ablation modes use different losses.
    cfg=fit['design']
    assert cfg['law']==m['law']
    assert fit['mode']in ('V32','NoCross','NoSurface')
    active_cross=fit['mode']!='NoCross'
    active_surface=fit['mode']!='NoSurface'
    target_syn=(r['syn_y']+r['wrep_y']*active_cross).sigmoid()
    target_amp=r['src_y'].sigmoid()
    good=r['both'];support=r['vis']
    ker=r['kernel']*good
    charge=(ker*target_syn).sum(1)/ker.sum(1).clamp_min(1.e-10)*target_amp*support
    def pool(x,mode):return t.segment_reduce(x,mode,lengths=r['num'])
    charge_sum=pool(charge,'sum')
    center=.5
    if cfg.get('neutral')=='event':center=(charge/(1+charge))[support].mean()
    if cfg.get('neutral')=='local':center=pool(charge/(1+charge),'mean')
    extra=branch(r['local_y'],r['src_local_y'],r['cs_y'],m['law'])
    target=r['y']+charge_sum/(1+charge_sum)-center+r['cs_y']*cfg['pair']*active_cross
    extra=extra*active_surface
    adjustment=extra.mean()if cfg.get('balance')else 0.
    target=target+cfg['edge']*(extra-adjustment)+cfg['scale']*(r['span_y'].relu()if cfg.get('broad')else r['span_y'])
    q=target.sigmoid()
    v=vector(m)
    u,w,h=forward(v,activated(r,m))
    bce=t.nn.functional.binary_cross_entropy_with_logits
    loss=bce(u,q)+bce(w[good],target_syn[good])+bce(h[support],target_amp[support])+.5*(v*v).sum()/len(q)
    check=dict(loss=float(loss),target=float(q.mean()),active=float((u>=0).double().mean()),bias=float((u.sigmoid()-q).mean()))
    errors={k:abs(fit[k]-x)for k,x in check.items()}
    assert max(errors.values())<1.e-7,errors
    # Independent chain rule for three learned channels, including W's auxiliary target.
    delta=u.sigmoid()-q
    P=w.sigmoid()
    alpha=h.sigmoid()*m['rho']**r['age']
    M=pool((r['kernel']*P).sum(1)*alpha,'sum')
    dM=pool((r['kernel']*P*(1-P)*r['wrep']).sum(1)*alpha,'sum')
    dw_main=(delta*m['G']/(1+M).square()*dM).mean()
    dw_aux=((P-target_syn)*r['wrep'])[good].mean()
    dW=dw_main+dw_aux+m['crossW']/len(q)
    dB=(delta*r['cross']).mean()+m['crossB']/len(q)
    response=activated(r,m)['surface']
    dD=(delta*response).mean()+m['surface']/len(q)
    direct=max(abs(float(x)-fit[k])for k,x in [('dW',dW),('dB',dB),('dD',dD)])
    assert direct<1.e-7,direct
    # Positive values at zero favour a zero coefficient under the nonnegative constraint.
    du_zero=(u-m['surface']*response).sigmoid()-q
    gD=float((du_zero*response).mean())
    gB=float((((u-m['crossB']*r['cross']).sigmoid()-q)*r['cross']).mean())
    center0=float(extra.mean())
    no_surface=(target-cfg['edge']*(extra-adjustment)).sigmoid()
    return dict(dW=float(dW),dB=float(dB),dD=float(dD),dWmain=float(dw_main),dWaux=float(dw_aux),
                grad_err=direct,gD_zero=gD,gB_zero=gB,signed_target=center0,centered=float(adjustment),delta_target=float((q-no_surface).mean()),
                loss_error=errors['loss'],target_error=errors['target'],balance_error=errors['bias'])
def compare(s,r,m):
    # Exactly the same incoming edges, ages and sender amplitudes are presented to each test.
    obs=activated(r,m)
    v=vector(m)
    def predict(z,ctx=obs):return forward(z,ctx)[0]
    U=predict(v)
    wrong=(U>=0)!=r['fired']
    assert not wrong.any()or U[wrong].abs().max()<1.e-5
    delay=t.segment_reduce((r['age']>0).double(),'sum',lengths=r['num'])>0
    first=r['launch']>0;paired=r['rep_count']>1
    groups={'first':first,'later':~first,'all':r['num']>0,'paired':paired,'unpaired':~paired,
            'delayed':delay,'one_tick':~delay}
    interventions={}
    for k in ('crossW','crossB','surface','span','context','launch','crossW+crossB','crossW+crossB+surface'):
        vv=v.clone()
        for z in k.split('+'):vv[keys.index(z)]=0.
        interventions[k]=predict(vv)
    # Unlike a direct coefficient removal, this also removes any dependence on agreement
    # in the conditional surface transform. No direct redundancy is hidden by the label.
    cold=branch(r['surface'],r['src_surface'],t.zeros_like(r['cross']),m['law'])
    vv=v.clone();vv[keys.index('crossW')]=0.;vv[keys.index('crossB')]=0.
    interventions['allAgreement']=predict(vv,dict(obs,surface=cold))
    interventions['linearAtSameWeights']=predict(v,r)
    rows=[]
    for intervention,x in interventions.items():
        delta=U-x
        if intervention=='surface'and m['law']!='linear':assert (delta<=1.e-7).all()
        for group,sel in groups.items():
            if not sel.any():continue
            rows.append(dict(scene=s,drop=intervention,group=group,rows=int(sel.sum()),spikes=int(((U>=0)&sel).sum()),
              lower=int(((delta< -1.e-7)&sel).sum()),higher=int(((delta>1.e-7)&sel).sum()),
              inhibited=int(((U<0)&(x>=0)&sel).sum()),assisted=int(((U>=0)&(x<0)&sel).sum()),
              robust_inhibited=int(((U< -1.e-5)&(x>1.e-5)&sel).sum()),robust_assisted=int(((U>1.e-5)&(x< -1.e-5)&sel).sum()),
              dU_sum=float(delta[sel].sum())))
    return rows,int(wrong.sum())
@t.no_grad()
def inspect(s,lock,arm):
    archive=T/f'retrain/models/{s}.json';deployed=T/f'runtimeB/{s}.json'
    assert digest(archive)==lock['archive'][s] and digest(deployed)==lock['runtime'][s]
    cfg=read(archive);run=read(deployed)
    m=cfg['models'][arm]
    assert m in run['models'].values()
    assert cfg['scene']==s and run['scene']==s
    e=scene(s);assert cfg['source']==run['source']==e.lock
    R=scales(e);a=Integrator(e,R,A);b=Integrator(e,R,H)
    # First check the entire frozen calibration computation using its own zero-surface proposal.
    base,original=traces(e,a,b,probe(a))
    assert original==cfg['trace']
    controls=[]
    for name,model in cfg['models'].items():
        fit=cfg['fit'][name]
        check=inspect_fit(base,model,fit)
        if name==arm:errors=check
        controls.append(dict(scene=s,arm=name,**check,b=model['b'],surface=model['surface'],
            crossW=model['crossW'],crossB=model['crossB'],target=fit['target'],bias=fit['bias']))
    del base
    # Now replace the proposal with the deployed nonlinear model.
    r,log=traces(e,a,b,m)
    assert [(x['seed'],x['group'])for x in log['starts']]==[(x['seed'],x['group'])for x in original['starts']]
    data,mismatch=compare(s,r,m)
    assert mismatch==log['mismatch']
    assert sha(cpu(e.token))==e.lock['token']
    meta=dict(scene=s,law=m['law'],archive=digest(archive),runtime=digest(deployed),**errors,
        **{k:log[k]for k in ('rows','edges','seeds','mismatch','launch','paired')},
        **{k:m[k]for k in ('crossW','crossB','span','surface','context')},first_gain=m['launch'],
        used_mib=t.cuda.max_memory_reserved()//2**20)
    with (D/f'work/{s}.json').open('x')as f:json.dump(dict(meta=meta,rows=data,controls=controls),f,allow_nan=False)
    print(s,m['law'],log['rows'],mismatch,errors['loss_error'],meta['used_mib'],flush=True)
if __name__=='__main__':
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(2910*2**20/t.cuda.get_device_properties(0).total_memory)
    t.backends.cuda.matmul.allow_tf32=False
    lock=read(T/'lockB.json')
    assert len(lock['archive'])==len(lock['runtime'])==28
    for s in all_scenes:
        if not (D/f'work/{s}.json').is_file():inspect(s,lock,sys.argv[1]);t.cuda.empty_cache()
