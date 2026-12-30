"""Compare one shared, fixed cold-start training and decoding profile to the historical budget."""
from audit5 import *
from param_audit import sha,flatten
from perf5 import source
from click5 import create,run,graph_files
from eval5 import fnv
import gc
def replay(arm,sc,records):
    saved=[z for z in records if z['source']=='True']
    with graph_files(arm,sc,archive=True,picks_only=True)as base:
        maps={}
        for f in (base/'obs').glob('pick*.npz'):
            with np.load(f)as d:maps[int(f.stem[4:])]=d['ids'].copy()
    seeds=[int(maps[int(z['src'])][int(z['y']),int(z['x'])])for z in saved]
    assert all(s==int(z['seed'])for s,z in zip(seeds,saved))
    ids=run(create(sc,4,'shared',arm=arm),seeds)
    for s,x,z in zip(seeds,ids,saved):
        assert len(x)==int(z['n']) and fnv(x)==int(z['hash'])
        yield dict(arm=arm,**{k:z[k]for k in ('scene','idx','click','direction','src','seed','x','y','n','hash')},sha256=hashlib.sha256(x.tobytes()).hexdigest())
def uniform():
    manifest={};detail=[];timing=[];hashes=[]
    d=defaultdict(dict)
    gate=digest(M/'shared5_weights.json')
    for sc in SCENES:
        before=json.loads((OUT/f'models/training_v5_{sc}.json').read_text())
        # Selection is based on the prior training schedule only, never a test label.
        arm='v5' if before['checkpoints']==[5500] and before['start']==0 else 'uniform'
        m=json.loads((OUT/f'models/training_{arm}_{sc}.json').read_text())
        assert m['checkpoints']==[5500] and m['start']==0 and m['init_sha256']==before['init_sha256']
        assert m['freeze_growth_at']==480000 and m['online']['exact_inheritance']
        assert len(m['online']['views'])==15 and m['online']['updates']==28
        cfg=m['cfg'].copy();cfg.pop('model_path')
        profile=dict(cfg=cfg,freeze_growth_at=m['freeze_growth_at'],readout=gate,epochs=28)
        tag=pref(arm)
        cal=OUT/f'models/aligned_{tag}{sc}.json'
        c=json.loads(cal.read_text())
        assert c['training']==60 and c['exact_features'] and c['exact_geometry']
        assert c['model_sha256']==digest(cal.with_suffix('.bin'))
        assert c['n']==m['n'] and c['fit_emitters']==1920 and c['validation_emitters']==256
        info=json.loads((OUT/f'models/graph_{arm}_{sc}.json').read_text())
        assert info['model_sha256']==m['model_sha256'] and info['n']==m['n']
        manifest[sc]=dict(arm=arm,config=sha(profile),steps=5500,gate=gate,model=m['model_sha256'],n=m['n'])
        append(d,'v4',read(OLD/f'metrics/results_guided_{sc}.csv'),['guarded'])
        append(d,'global',read(M/f'global5_{sc}.csv'),['default'])
        shared=read(M/f'shared5_{sc}.csv')
        append(d,'global',shared)
        a=read(M/f'aligned_{tag}{sc}.csv')
        a=[dict(z,arm='uniform',method='default')for z in a if z['method']=='aligned_scale']
        append(d,'uniform',a)
        sig='uniform'if arm=='uniform'else 'shared'
        b=read(M/f'{sig}5_{sc}.csv')
        append(d,'uniform',[dict(z,arm='uniform')for z in b])
        timing.extend(read(M/f'perf_{sig}_{sc}.csv'))
        hashes.extend(replay(arm,sc,b));gc.collect()
        print('profile and replay',sc,arm,len(b),len(hashes),flush=True)
    assert len({z['config']for z in manifest.values()})==1 and len(hashes)==402
    assert checkrows(d)==(761,402)
    (M/'uniform5_manifest.json').write_text(json.dumps(dict(profile=profile,scenes=manifest),indent=2)+'\n')
    output('archive_replay_uniform',hashes)
    output('uniform5_timing',timing)
    results=[];pairs=[]
    for g in ('all','small','large','five','B','B_five','reverse','reverse_cross','in','out','scan97_clean',*SCENES):
        qs=[q for q,r in d['v4.guarded'].items() if g in groups(r)]
        for k in d:
            results.append(dict(group=g,method=k,n=len(qs),**desc([d[k][q]for q in qs])))
            if k!='uniform.shared':pairs.append(pair(g,k,'uniform.shared',qs,d))
        print(g,*(round(100*x['iou'],2)for x in results if x['group']==g))
    for q,r in d['v4.guarded'].items():
        if r['click']=='0' and r['direction']=='A':
            detail.append(dict(**{k:r[k] for k in ('scene','idx','name','size','src','view','source','x','y')},
                                **{k:t[q]['iou']for k,t in d.items()},coverage_uniform=d['uniform.shared'][q]['coverage']))
    output('uniform5_summary',results);output('uniform5_pairs',pairs);output('uniform5_detail',detail)
    assert len(timing)==sum(int(r['seed'])>=0 and r['source']=='True'for r in d['uniform.shared'].values())
    print('latency valid n, P50, P95, CPU',len(timing),np.percentile([float(x['ms'])for x in timing],[50,95]),100*sum(float(x['sum_cpu_ms'])for x in timing)/sum(float(x['sum_wall_ms'])for x in timing))
if __name__=='__main__':uniform()
