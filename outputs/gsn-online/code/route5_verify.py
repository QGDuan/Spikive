"""CPU-only reproducibility audit and diagnostic leave-physical-environment ablations.
Never updates the frozen model. Stage data use matched, previously rendered masks.
"""
from collections import defaultdict
import hashlib,json
import numpy as np
from route5 import Router,FEATURES,METRICS,MODEL,physical
from route5_train import DATA,read,save,solve,ARMS,SCENES,load,rows,key,groups,PAIR_KEYS
import time
from statistics import median

SCHEMA=tuple(FEATURES)
def verify_fit():
    rows_=[z for z in read(DATA) if int(z['seed'])>=0]
    params=json.loads(MODEL.read_text())
    assert list(SCHEMA)==params['features']
    X=np.array([[float(z[k]) for k in SCHEMA] for z in rows_])
    D=np.array([float(z['paired_delta']) for z in rows_])
    env=np.array([physical(z['scene']) for z in rows_])
    arm=np.array([z['arm'] for z in rows_])
    assert len(X)==401+393+393
    health={}; variants={}
    for e in sorted(set(env)):
        mask=env!=e
        fold=params['folds'][e]
        assert fold['pairs']==int(mask.sum())
        assert fold['trained_on']==sorted(set(env[mask]))
        assert e not in fold['trained_on']
        digest=hashlib.sha256(X[mask].tobytes()+D[mask].tobytes()).hexdigest()
        assert digest==fold['sha256']
        # Destroy *all* held-out features and labels. The training arrays stay identical.
        XX=X.copy();DD=D.copy();XX[~mask]=np.nan;DD[~mask]=np.nan
        w,b=solve(XX[mask],DD[mask])
        assert np.allclose(w,fold['W'],rtol=0,atol=1e-8)
        assert abs(b-fold['B'])<1e-8
        health[e]=dict(n_train=int(mask.sum()),n_test=int((~mask).sum()),excluded=True)
        variants[e]={}
        for name,cols,t in [('size',slice(0,2),mask),('trust',slice(2,4),mask),
                      ('four',slice(None),mask),('old_only',slice(None),mask&(arm=='old')),
                      ('no_guided',slice(None),mask&(arm!='guided')),
                      ('no_dtu',slice(None),mask&~np.isin(env,['scan97','scan24']))]:
            if np.any(env[t]==e):raise RuntimeError('held-out rows in training set')
            w,b=solve(XX[t,cols],DD[t])
            ww=np.zeros(len(SCHEMA));ww[cols]=w
            variants[e][name]=ww,b
    return health,variants

def audit():
    health,variants=verify_fit()
    table=read(METRICS/'route5_v4_pairs.csv')
    saved={(z['arm'],key(z)):z for z in table};assert len(saved)==2283
    fields={(z['arm'],tuple(z[k]for k in PAIR_KEYS[:-1])):z for z in read(DATA)}
    result=[]; clicks=[]; checked=0;excluded=0; times=[]
    for arm in ARMS:
        group=defaultdict(list)
        for sc in SCENES:
            net=load(sc,arm)
            router=Router(sc,net)
            assert router.excluded==physical(sc)
            cases=defaultdict(list)
            for z,r,s,g in rows(sc,arm):cases[key(z)[:-1]].append((z,r,s,g))
            for q,items in cases.items():
                z,r,_,_=items[0];seed=int(z['seed'])
                delta=np.mean([float(b['iou'])-float(a['iou'])for a,b,_,_ in items])
                if seed>=0:
                    left=net.core.click(seed)[0]
                    right=net.click(seed)[0]
                    x=router.features(seed,left,right)
                    # Order within either pulse set must not matter.
                    assert np.array_equal(router.features(seed,np.r_[seed,left[:0:-1]],np.r_[seed,right[:0:-1]]),x)
                    prev=fields[arm,q]
                    assert np.array_equal(x,np.array([float(prev[f])for f in SCHEMA]))
                    p={k:bool(x@w+b>0) for k,(w,b) in variants[physical(sc)].items()}
                    t=[]
                    for _ in range(17):
                        t0=time.perf_counter_ns()
                        selected=router.choose(seed,left,right)
                        t.append((time.perf_counter_ns()-t0)*1e-6)
                        assert selected==p['four']
                    ms=float(median(t)); times.append(ms); checked+=1
                else:
                    assert not router.choose(seed,[],[])
                    p={k:False for k in variants[physical(sc)]};ms=''
                    excluded+=1
                clicks.append(dict(arm=arm,**dict(zip(PAIR_KEYS[:-1],q)),seed=seed,router_ms=ms,
                          **{k:int(v)for k,v in p.items()},same_pick_oracle=int(delta>0)))
                for z,r,s,g in items:
                    item=saved[(arm,key(z))]
                    assert int(item['second'])==int(p['four'])
                    metric={k:float((r if val else z)['iou'])for k,val in p.items()}
                    assert metric['four']==float(item['learned'])
                    metric.update(local=float(z['iou']),relay=float(r['iou']),same=float(s['iou']),guarded=float(g['iou']),
                                  same_pick_oracle=float((r if delta>0 else z)['iou']))
                    for k in groups({**z,'local_view':str(sc=='scan97' and z['view']=='14')}):group[k].append(metric)
                    if z['source']=='True':
                        group['all_sources'].append(metric)
                        if z['direction']=='A' and z['size']!='dtu':
                            group['five_'+sc].append(metric)
                            group['five_'+sc+'_'+z['size']].append(metric)
        for k,items in group.items():
            result.append(dict(arm=arm,group=k,n=len(items),**{name:np.mean([z[name]for z in items])for name in items[0]}))
    assert checked+excluded==3*402
    save(METRICS/'route5_ablation.csv',result)
    save(METRICS/'route5_cpu.csv',clicks)
    rec=dict(pairs=checked,misses=excluded,projections=len(table),folds=health,
             median_ms=np.median(times),p95_ms=np.percentile(times,95),repeats=17,
             quantile_scope='decision only, valid V4 source clicks, no propagation',
             model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest())
    (METRICS/'route5_verified.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(json.dumps(rec,indent=2))
if __name__=='__main__':audit()
