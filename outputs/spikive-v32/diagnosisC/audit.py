"""V32C train-only reconstruction of relative grid response, selected dimension and deployment activity."""
from pathlib import Path
import os,sys,hashlib
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent;T=D.parent
def guard(event,args):
    if event!='open'or not isinstance(args[0],str):return
    p=Path(args[0]).absolute()
    if args[2]&(os.O_WRONLY|os.O_RDWR):
        if '/outputs/'in str(p)and not p.is_relative_to(D):raise PermissionError(p)
    elif p.is_relative_to(T):
        part=p.relative_to(T).parts
        if part[0]not in ['code','diagnosisC','lockC.json','refine','runtimeC']:raise PermissionError(p)
        if part[0]=='refine'and part[1]not in ['models','config.json']:raise PermissionError(p)
    elif ('/outputs/'in str(p)or'/Spikive/'in str(p))and any(a in str(p)for a in ('/judge/','/references/','/predictions/','/masked/','/features32/')):raise PermissionError(p)
sys.addaudithook(guard)
sys.path.insert(0,str(T/'code'))
from fit32c import Angular,apertures,forward,traces,contrast,LAWS,t,read,scene,keys,A,H,all_scenes,gpu,cpu,sha,probe,hd
def projected(e,R):
    # Compare row differences after arbitrary camera-wise offsets. Separately test every camera's centering.
    rows=np.random.default_rng(324302).choice(4096,96,replace=False)
    pos=np.arange(4096)
    r=np.maximum(abs(rows[:,None]//64-pos//64),abs(rows[:,None]%64-pos%64))
    inv=1./np.maximum(r,1)*(r>0)
    mean_inv=inv.sum(1)
    ring=(r>2)&(r<=16)
    grid=cpu(R.reshape(15,4096,5)).astype('f8')
    err=np.zeros(5)
    for v in range(15):
        s=cpu(e.tab[v][gpu(rows)]).astype('f8')
        base=-.5*s.mean(1)
        for j in [1,2,4,8,16]:
            a=(r>j//2)&(r<=j)
            base+=(-.5 if j==1 else .25)*(a*s).sum(1)/a.sum(1)
        u=np.maximum(s,0)**2
        u[r==0]=0.
        raw=np.stack([u.mean(1),(u*u).mean(1),(u*inv).sum(1)/mean_inv,(u*ring).sum(1)/ring.sum(1)],1)
        truth=np.c_[base,.5*np.log(np.maximum(raw,1.e-12))]
        centered=grid[v,rows]
        err=np.maximum(err,np.max(abs((truth-truth[0])-(centered-centered[0])),axis=0))
    offset=abs(grid.mean(1)).max()
    assert np.max(err)<2.e-5 and offset<2.e-5
    return grid.reshape(-1,5),err,offset
def seed_means(e,grid,log,ctx,r):
    # Exactly the two disjoint training groups; no query, mask, class or image from evaluation.
    grouped={c.sub:float(c.sd)for c in ctx}
    seeds=np.array([d['seed']for d in log['starts']])
    ids=cpu(e.obs[gpu(seeds)])
    cursor=0;error=0.
    for i,k in enumerate(log['starts']):
        n=k['taken']
        for col,bits in [('angles',k['group']),('angles_y',(A|H)^k['group'])]:
            use=ids[i][(ids[i]>=0)&((bits&(1<<np.arange(15)))>0)]
            assert len(use)>0
            a,b,c,d,z=grid[use].mean(0)
            val=np.array([a,0,0,0,0,0])+grouped[bits]*np.array([0,b,c,d,z,b-d])
            if col=='angles_y':val/=grouped[bits]
            error=max(error,float(np.max(abs(cpu(r[col][cursor:cursor+n])-val[None]))))
        cursor+=n
    assert cursor==len(r['x']) and error<2.e-5
    return error
def vector(m):return gpu(np.asarray([m[k]for k in keys],dtype='f8'))
def adjusted(r,m):
    j=LAWS.index(m['angle'])
    return dict(r,surface=contrast(r['surface'],r['src_surface'],r['cross'],m['law']),span=r['angles'][:,j])
def audit_loss(r,m,fit):
    cfg=fit['design'];assert cfg['angle']==m['angle']and cfg['law']==m['law']
    assert fit['mode']=='V32'
    j=LAWS.index(m['angle'])
    amp=r['src_y'].sigmoid();syn=(r['syn_y']+r['wrep_y']).sigmoid()
    w=r['kernel']*r['both'];i=(w*syn).sum(1)/w.sum(1).clamp_min(1.e-10)*amp*r['vis']
    M=t.segment_reduce(i,'sum',lengths=r['num'])
    ref=.5
    if cfg.get('neutral')=='event':ref=(i/(1+i))[r['vis']].mean()
    if cfg.get('neutral')=='local':ref=t.segment_reduce(i/(1+i),'mean',lengths=r['num'])
    local=contrast(r['local_y'],r['src_local_y'],r['cs_y'],m['law'])
    extent=r['angles_y'][:,j]
    credit=t.ones_like(local)
    if cfg.get('balance') and cfg.get('share'):
        factor={'radius':1.,'mass':2.}[cfg['share']]
        share=(1+t.exp(-extent*factor)).reciprocal()
        credit=share*len(share)/share.sum()
    assert abs(float(credit.mean())-1)<1.e-9
    rebate=local.mean()if cfg.get('balance')else 0.
    calibrated=local-rebate*credit
    if cfg.get('balance'):assert abs(float(calibrated.mean()))<1.e-9
    plain=r['y']+M/(1+M)-ref+cfg['pair']*r['cs_y']+cfg['edge']*(local-rebate)
    target=r['y']+M/(1+M)-ref+cfg['pair']*r['cs_y']+cfg['edge']*calibrated
    if cfg.get('align')=='events':extent=extent-extent.mean()
    if cfg.get('align')=='one':extent=t.logaddexp(extent,t.zeros_like(extent))-np.log(2.)
    if cfg.get('align')=='energy':extent=t.minimum(t.expm1(extent),t.ones_like(extent))
    q=(target+cfg['scale']*(extent.relu()if cfg.get('broad')else extent)).sigmoid()
    delta=q-plain.sigmoid()
    terms=adjusted(r,m);v=vector(m);u,W,h=forward(v,terms)
    bce=t.nn.functional.binary_cross_entropy_with_logits
    loss=bce(u,q)+bce(W[r['both']],syn[r['both']])+bce(h[r['vis']],amp[r['vis']])+.5*(v*v).sum()/len(q)
    err=abs(float(loss)-fit['loss'])
    assert err<1.e-7 and abs(float(q.mean())-fit['target'])<1.e-7
    g0=float((((u-m['span']*terms['span']).sigmoid()-q)*terms['span']).mean())
    g1=float(((u.sigmoid()-q)*terms['span']).mean()+m['span']/len(q))
    return dict(loss_error=err,zero_gradient=g0,final_gradient=g1,teacher_shift=float(delta.mean()),
        share=cfg.get('share')or'none',credit_mean=float(credit.mean()),credit_sd=float(credit.std()),
        local_mean=float(calibrated.mean()),share_shift=float((target.sigmoid()-plain.sigmoid()).mean()))
@t.no_grad()
def process(s,lock):
    filename=T/f'refine/models/{s}.json';runtime=T/f'runtimeC/{s}.json'
    assert hd(filename)==lock['archive'][s]and hd(runtime)==lock['runtime'][s]
    cfg=read(filename);dep=read(runtime);m=cfg['models']['V32C']
    assert dep['models']['V32C']==m and dep['source']==cfg['source']
    e=scene(s);assert e.lock==cfg['source']
    R=apertures(e);a=Angular(e,R,A);b=Angular(e,R,H)
    grid,err,off=projected(e,R)
    fit,original=traces(e,a,b,probe(a))
    assert original==cfg['trace']
    metrics=audit_loss(fit,m,cfg['fit']['V32C']);del fit
    r,log=traces(e,a,b,m)
    assert [(d['seed'],d['group'])for d in log['starts']]==[(d['seed'],d['group'])for d in original['starts']]
    seed_err=seed_means(e,grid,log,(a,b),r)
    rr=adjusted(r,m);assert t.equal(rr['span'],r['span'])
    z=vector(m);u=forward(z,rr)[0]
    mismatch=(u>=0)!=r['fired']
    assert int(mismatch.sum())==log['mismatch'] and (not mismatch.any()or u[mismatch].abs().max()<1.e-5)
    z[keys.index('span')]=0.
    bare=forward(z,rr)[0]
    assert sha(cpu(e.token))==e.lock['token']
    result=dict(scene=s,archive=hd(filename),runtime=hd(runtime),channel=m['angle'],span=m['span'],
        **{k:log[k]for k in ('rows','edges','seeds','mismatch','launch')},**metrics,
        **dict(zip(['diff_'+name for name in LAWS[:5]],err)),center=off,seed_error=seed_err,
        inhibited=int(((u<0)&(bare>=0)).sum()),assisted=int(((u>=0)&(bare<0)).sum()),
        MiB=t.cuda.max_memory_reserved()//2**20)
    print(s,m['angle'],log['rows'],log['mismatch'],seed_err,max(err),metrics['loss_error'],result['MiB'],flush=True)
    return result
if __name__=='__main__':
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(2910*2**20/t.cuda.get_device_properties(0).total_memory)
    t.backends.cuda.matmul.allow_tf32=False
    lock=read(T/'lockC.json')
    assert len(lock['archive'])==len(lock['runtime'])==28
    for s in all_scenes:
        out=D/f'work/{s}.csv'
        if out.exists():continue
        res=process(s,lock);pd.DataFrame([res]).to_csv(out,index=False,mode='x')
        t.cuda.empty_cache()
    pd.concat([pd.read_csv(D/f'work/{s}.csv')for s in all_scenes]).to_csv(D/'curves.csv',index=False,mode='x')
