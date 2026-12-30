"""Score one common linear model. Verify batch, scalar and archive rays."""
from stage5 import OUT,TMP,SCENES,cfg,path_for
from perf5 import save
import time,json,sys,numpy as np
M=OUT/'metrics'
def scores(sc,arm='v5'):
    tag='shared5' if arm=='v5' else arm+'5'
    cfg(arm,sc)
    import score_rbf as S
    import torch
    from scalebatch import load_aligned,reference_click,ScaleBatch5
    from eval_extended import all_masks,pick,fnv
    from batch5_source import graph_files
    torch.set_num_threads(1);S.setup_device()
    path=path_for(arm,sc);rend=S.Renderer(path)
    p,f=load_aligned(sc,archive=True,arm=arm,gate='shared')
    tasks=[z for z in S.cases(False) if z['scene']==sc]
    seeds={k:pick(path,k) for k in set(z['src']for z in tasks)}
    with graph_files(arm,sc,archive=True,picks_only=True)as base:
        for k,v in seeds.items():
            with np.load(base/f'obs/pick{k}.npz')as d:assert np.array_equal(v,d['ids'])
    rays=[int(seeds[z['src']][z['y'],z['x']])for z in tasks]
    batches=ScaleBatch5(p,f,threads=8)
    sets=batches.clicks(rays)
    assert all(np.array_equal(x,y)for x,y in zip(sets,batches.clicks(rays,threads=1)))
    results=[];runtime=[]
    for z,s,ids in zip(tasks,rays,sets):
        assert np.array_equal(reference_click(p,f,s),ids)
        if s<0:continue
        local=p.branch(s,False)[0];relay=p.branch(s,True)[0]
        margin=p.router.margin(s,local,relay)
        runtime.append(dict(z,seed=s,logit=margin,relay=int(margin>0),scale=f.last['route'],n=len(ids),hash=fnv(ids)))
    labels=list(S.ground_truth(S.RUN/'scenes'/sc,rend))
    with torch.no_grad():
        for z,s,ids in zip(tasks,rays,sets):
            name,size,env,views=labels[z['idx']]
            for v,(gt,neg) in views.items():
                A,pix=all_masks(rend,v,dict(shared=(ids,)))
                raw=pix['shared'];pred=raw>=.5
                results.append(dict(z,seed=s,arm='global',name=name,size=size,env=env,view=v,source=v==z['src'],method='shared',n=len(ids),hash=fnv(ids),
                         **S.score(pred,gt),norm_iou=S.score((A>.05)&(raw>=.5*A),gt)['iou'],
                         coverage=(A[gt]>=.5).mean(),gt_px=int(gt.sum()),bleed=int((pred&neg).sum()) if neg is not None else ''))
                if z['direction']=='A' and z['click']==0:
                    folder=TMP/'shared_masks'/arm;folder.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(folder/f"{sc}_{z['idx']}_{v}.npz",shared=pred)
    save(M/f'{tag}_votes_{sc}.csv',runtime)
    save(M/f'{tag}_{sc}.csv',results)
    print(sc,len(rays),len(results),flush=True)
def aggregate():
    import audit5 as a
    d=a.defaultdict(dict)
    for sc in SCENES:
        a.append(d,'v4',a.read(a.OLD/f'metrics/results_guided_{sc}.csv'),['guarded'])
        a.append(d,'global',a.read(M/f'global5_{sc}.csv'),['default'])
        a.append(d,'global',a.read(M/f'shared5_{sc}.csv'))
    assert a.checkrows(d)==(761,402)
    results=[];pairs=[]
    for g in ('all','small','large','five','B','B_five','reverse','reverse_cross','in','out','scan97_clean',*SCENES):
        qs=[q for q,r in d['v4.guarded'].items() if g in a.groups(r)]
        for k in d:
            results.append(dict(group=g,method=k,n=len(qs),**a.desc([d[k][q]for q in qs])))
            if k!='global.shared':pairs.append(a.pair(g,k,'global.shared',qs,d))
        print(g,*(round(100*x['iou'],2)for x in results if x['group']==g))
    a.output('shared5_summary',results);a.output('shared5_pairs',pairs)
if __name__=='__main__':
    if sys.argv[1]=='all':
        import subprocess
        for sc in SCENES:
            if '--refresh' in sys.argv or not (M/f'shared5_{sc}.csv').is_file():subprocess.run([sys.executable,'-u',__file__,sc],check=True)
        aggregate()
    elif sys.argv[1]=='aggregate':aggregate()
    else:scores(*sys.argv[1:])
