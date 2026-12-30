"""Fixed controls on all eight scenes. Never use a reference IoU to choose a mask."""
import numpy as np,sys,time,json
from stage5 import OUT,SCENES,TMP,cfg,path_for
from perf5 import save
M=OUT/'metrics'
def scores(sc):
    cfg('v5',sc)
    import score_rbf as S
    import torch
    from scalebatch import load_aligned,reference_click
    from eval_extended import all_masks,pick,fnv
    torch.set_num_threads(1);S.setup_device()
    path=path_for('v5',sc);rend=S.Renderer(path)
    p,f=load_aligned(sc,archive=True)
    assert np.shares_memory(p.model[0],f.window)and np.shares_memory(p.model[2],f.cut)
    fixed=p.model.copy()
    controls={'default':fixed}
    for name,v in [('minus5',-5),('plus5',5)]:
        altered=fixed.copy()
        z=altered[1:]
        z[z>0]=np.clip(z[z>0].astype('i4')+v,1,100).astype('u1')
        controls[name]=altered
    same=fixed.copy();same[0]=0;controls['sync_only']=same
    missing=fixed.copy();missing[1]=0;missing[2]=53;controls['fixed_b']=missing
    labels=list(S.ground_truth(S.RUN/'scenes'/sc,rend))
    tasks=[z for z in S.cases(False) if z['scene']==sc]
    seeds={k:pick(path,k) for k in set(z['src']for z in tasks)}
    baseline={(int(r['idx']),r['direction'],int(r['click']),int(r['view'])):r for r in S.read(M/f'aligned_{sc}.csv') if r['method']=='aligned_scale'}
    records=[];decision=[]
    with torch.no_grad():
        for z in tasks:
            choices={}
            s=int(seeds[z['src']][z['y'],z['x']])
            for name,policy in controls.items():
                p.model[:]=policy
                choices[name]=(reference_click(p,f,s),)
            p.model[:]=fixed
            if s<0:
                choices['common_rule']=(np.empty(0,'i4'),);route=-1;u=[0.]*3
            else:
                local=p.branch(s,False)[0];relay=p.branch(s,True)[0]
                d=f.posterior(s)
                _=f.click(s,base=local,direct=False)
                scale=f.scratch[:f.last['candidate_n']].copy()
                options=[local,relay,scale]
                u=[f._measure(ans,*d[:3])for ans in options]
                route=int(np.argmax(u))
                choices['common_rule']=(options[route],)
            decision.append(dict(z,seed=s,route=route,local=u[0],relay=u[1],scale=u[2]))
            name,size,env,views=labels[z['idx']]
            for v,(gt,neg) in views.items():
                A,pix=all_masks(rend,v,choices)
                old=baseline[z['idx'],z['direction'],z['click'],v]
                assert s==int(old['seed'])
                for k,raw in pix.items():
                    pred=raw>=.5;ids=choices[k][0]
                    r=dict(z,seed=s,arm='global',name=name,size=size,env=env,view=v,source=v==z['src'],method=k,n=len(ids),hash=fnv(ids),
                         **S.score(pred,gt),norm_iou=S.score((A>.05)&(raw>=.5*A),gt)['iou'],
                         coverage=(A[gt]>=.5).mean(),gt_px=int(gt.sum()),bleed=int((pred&neg).sum()) if neg is not None else '')
                    if k=='default':
                        assert int(old['hash'])==r['hash'] and abs(r['iou']-float(old['iou']))<1.e-9
                    records.append(r)
    save(M/f'global5_votes_{sc}.csv',decision)
    save(M/f'global5_{sc}.csv',records)
    print('verified',sc,len(records),flush=True)
def aggregate():
    import audit5 as a
    d=a.defaultdict(dict)
    for sc in SCENES:
        a.append(d,'v4',a.read(a.OLD/f'metrics/results_guided_{sc}.csv'),['guarded'])
        a.append(d,'global',a.read(M/f'global5_{sc}.csv'))
    assert a.checkrows(d)==(761,402)
    results=[];pairs=[]
    for g in ('all','small','large','five','B','B_five','reverse','reverse_cross','in','out','scan97_clean',*SCENES):
        qs=[q for q,r in d['v4.guarded'].items() if g in a.groups(r)]
        if not qs:continue
        for k in d:
            results.append(dict(group=g,method=k,n=len(qs),**a.desc([d[k][q]for q in qs])))
            if k!='global.default':pairs.append(a.pair(g,'global.default',k,qs,d))
        print(g,*(round(100*x['iou'],2)for x in results if x['group']==g))
    a.output('global5_summary',results);a.output('global5_pairs',pairs)
if __name__=='__main__':
    if sys.argv[1]=='all':
        import subprocess
        for sc in SCENES:
            if not (M/f'global5_{sc}.csv').is_file():subprocess.run([sys.executable,'-u',__file__,sc],check=True)
        aggregate()
    elif sys.argv[1]=='aggregate':aggregate()
    else:scores(sys.argv[1])
